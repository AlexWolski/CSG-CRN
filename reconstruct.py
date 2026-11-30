import os
import sys
import copy
import math
import signal
import argparse
import numpy as np
import trimesh
import traceback
import torch
import time

from datetime import timedelta
from torch.utils.data import Subset
from networks.csg_crn import CSG_CRN
from mesh_to_sdf.utils import scale_to_unit_sphere
from losses.loss import Loss
from losses.reconstruction_loss import ReconstructionLoss
from view_sdf import SdfModelViewer
from utilities.constants import SEPARATE_PARAMS, INIT_RECON, NEAR_SURFACE_SAMPLE_FACTOR
from utilities.csg_model import CSGModel, MIN_BOUND, MAX_BOUND, MAX_SDF_VALUE, get_primitive_name, get_operation_name, add_sdf, subtract_sdf
from utilities.data_augmentation import RotationAxis
from utilities.data_processing import NEAR_SURFACE_FOLDER, SURFACE_FOLDER, UNIFORM_FOLDER
from utilities.device_utils import get_device
from utilities.sampler_utils import sample_from_mesh, sample_points_mesh_surface
from utilities.accuracy_metrics import compute_chamfer_distance
from utilities.csg_to_mesh import csg_to_mesh
from utilities.train_step import TrainStep
from utilities.train_utils import train_one_epoch, init_optimizer, save_model


# Parse commandline arguments
def options():
	parser = argparse.ArgumentParser()

	parser.add_argument('--model_params', type=str, required=True, help='Load model parameters from file.')
	parser.add_argument('--input_file', type=str, required=True, help='Model file or SDF dataset directory to reconstruct.')
	parser.add_argument('--num_cascades', type=int, help='Number of refinement passes before back-propagating. Total generated primitives = num_prims + (num_prims * num_cascades)')
	parser.add_argument('--test_time_optimize', type=int, default=0, help='Number of steps to fine-tune the model on the input before reconstructing it. Only supports SDF dataset directory inputs.')
	parser.add_argument('--export_model_params', type=str, help='Save the test time optimized model parameters to file.')
	parser.add_argument('--no_prune', default=False, action='store_true', help='Disable primitive pruning post-processing. By default, primitives that harm or don\'t increase accuracy are omitted.')
	parser.add_argument('--no_dynamic_min_scale', default=False, action='store_true', help='Disable the minimum primitive scale post-processing. By default, the minimum scale is increased to ensure all primitives are captured by the marching cubes resolution.')
	parser.add_argument('--num_acc_points', type=int, default=30000, help='Number of points to use when computing accuracy.')
	parser.add_argument('--recon_resolution', type=int, default=256, help='Voxel resolution to use for the marching cubes algorithm when computing accuracy.')
	parser.add_argument('--num_view_points', type=int, default=10000, help='Number of points to visualize the output.')
	parser.add_argument('--point_size', type=int, default=3, help='Size to render each point of the point cloud.')
	parser.add_argument('--device', type=str, default=[], nargs='*', help='Select preferred inference device. Reconstruction only supports a single device')

	args = parser.parse_args()
	return args

# Initialize model from parameters file.
def load_model(model_params, device, num_cascades=None):
	# Load model parameters and arguments
	torch.serialization.add_safe_globals([argparse.Namespace, Subset, RotationAxis, timedelta])
	save_data = torch.load(model_params, weights_only=True, map_location=device)
	state_dict = save_data['model']
	saved_args = save_data['args']
	init_model_state_dict = save_data['init_model']
	prev_cascades_list = save_data['prev_cascades_list']

	# Overwrite num_cascades when provided
	if num_cascades is not None:
		saved_args.num_cascades = num_cascades

	# Fallback for new arguments
	saved_args.excess_loss_weight = getattr(saved_args, 'excess_loss_weight', None)
	saved_args.residual_only_training = getattr(saved_args, 'residual_only_training', False)
	saved_args.max_sub_prims = getattr(saved_args, 'max_sub_prims', None)

	predict_blending = not saved_args.no_blending
	predict_roundness = not saved_args.no_roundness

	# Initialize model
	model = CSG_CRN(
		saved_args.num_prims,
		CSGModel.num_shapes,
		CSGModel.num_operations,
		saved_args.num_input_points,
		saved_args.sample_dist,
		saved_args.input_sampling_method,
		saved_args.surface_uniform_ratio,
		device,
		saved_args.encoder_layers,
		saved_args.encoder_trans_conv_layers,
		saved_args.encoder_trans_fc_layers,
		saved_args.prim_decoder_layers,
		saved_args.regressor_layers,
		not saved_args.no_extended_input,
		predict_blending,
		predict_roundness,
		not saved_args.no_extended_pooling,
		saved_args.no_batch_norm,
		residual_only_training=saved_args.residual_only_training,
		max_sub_prims=saved_args.max_sub_prims
	)

	model.load_state_dict(state_dict, strict=False)
	model.set_operation_weight(subtract_sdf, add_sdf, saved_args.sub_weight)
	model.eval()

	return (model, saved_args, init_model_state_dict, prev_cascades_list)


# Load sample points from file
def load_mesh_and_samples(input_file, saved_args, num_acc_points, device):
	mesh = trimesh.load(input_file)
	mesh = scale_to_unit_sphere(mesh)

	num_uniform_samples = math.ceil(saved_args.num_input_points * saved_args.surface_uniform_ratio)
	num_surface_samples = math.floor(saved_args.num_input_points * (1 - saved_args.surface_uniform_ratio))

	# Compute samples
	(
		uniform_points, uniform_distances,
		near_surface_points, near_surface_distances,
		surface_points
	) = sample_from_mesh(mesh, num_uniform_samples, num_acc_points, num_surface_samples, saved_args.sample_dist)

	# Combine samples
	uniform_samples = torch.cat((uniform_points, uniform_distances.unsqueeze(-1)), dim=-1).unsqueeze(0).to(device)
	near_surface_samples = torch.cat((near_surface_points, near_surface_distances.unsqueeze(-1)), dim=-1).unsqueeze(0).to(device)
	surface_points = surface_points.unsqueeze(0).to(device)

	return (mesh, uniform_samples, near_surface_samples, surface_points)


# Given an SDF dataset directory and target sample filename, load and return the uniform, near-surface, and surface SDF samples.
# The first element of the tuple is always None since it represents a mesh file that does not exist.
def load_dataset_samples(data_dir, input_file, saved_args, num_acc_points, device):
	file_rel_path = os.path.relpath(input_file, os.path.join(data_dir, SURFACE_FOLDER))

	num_uniform_samples = math.ceil(saved_args.num_input_points * saved_args.surface_uniform_ratio)
	num_surface_samples = math.floor(saved_args.num_input_points * (1 - saved_args.surface_uniform_ratio))

	uniform_samples = np.load(os.path.join(data_dir, UNIFORM_FOLDER, file_rel_path))[:num_uniform_samples]
	near_surface_samples = np.load(os.path.join(data_dir, NEAR_SURFACE_FOLDER, file_rel_path))[:num_surface_samples]
	surface_points = np.load(os.path.join(data_dir, SURFACE_FOLDER, file_rel_path))[:num_acc_points]

	uniform_samples = torch.from_numpy(uniform_samples).unsqueeze(0).to(device)
	near_surface_samples = torch.from_numpy(near_surface_samples).unsqueeze(0).to(device)
	surface_points = torch.from_numpy(surface_points).unsqueeze(0).to(device)

	return (None, uniform_samples, near_surface_samples, surface_points)


# Randomly sample input points
def combine_samples(uniform_samples, near_surface_samples, num_input_points):
	input_samples = torch.cat((uniform_samples, near_surface_samples), dim=1)

	# Shuffle data samples
	input_samples = input_samples[:, torch.randperm(num_input_points)]

	# Add batch dimension
	return input_samples


def pretty_print_tensor(message, tensor):
	print(message, end='')

	raw_list = tensor.tolist()[0]
	pretty_list = [f'{item:.5f}' for item in raw_list]

	print(pretty_list)


def print_csg_commands(csg_model):
	count = 1

	for command in csg_model.csg_commands:
		shape_weights = command['shape weights']
		operation_weights = command['operation weights']

		print(f'Command {count}:')
		print(f'Shape:\t\t{get_primitive_name(shape_weights)}')
		print(f'Operation:\t{get_operation_name(operation_weights)}\t[{operation_weights.tolist()}]')
		pretty_print_tensor('Translation:\t', command['translations'])
		pretty_print_tensor('Rotation:\t', command['rotations'])
		pretty_print_tensor('Scale:\t\t', command['scales'])

		if command['blending'] is not None:
			pretty_print_tensor('Blending:\t', command['blending'])

		if command['roundness'] is not None:
			pretty_print_tensor('Roundness:\t', command['roundness'])

		print('')
		count += 1


def compute_recon_loss(near_surface_samples, uniform_samples, surface_points, csg_model, loss_metric, excess_loss_weight):
	recon_loss = ReconstructionLoss(loss_metric, excess_loss_weight)
	return recon_loss.forward(near_surface_samples, uniform_samples, surface_points, csg_model)


def compute_chamfer_distance_mesh(target_points, recon_mesh, num_acc_points, device):
	recon_points = sample_points_mesh_surface(recon_mesh, num_acc_points).unsqueeze(0).to(device)
	return compute_chamfer_distance(target_points, recon_points, no_grad=True)


def model_inference(model, saved_args, init_model_state_dict, prev_cascades_list, near_surface_samples, uniform_samples):
	csg_model = None

	if saved_args.cascade_training_mode == INIT_RECON:
		# Run a forward pass on the initial reconstruction model.
		current_state_dict = copy.deepcopy(model.state_dict())
		model.load_state_dict(init_model_state_dict, strict=False)
		csg_model = model.forward_step(near_surface_samples, uniform_samples)
		# Revert the CSGCRN model to the reconstruction weights.
		model.load_state_dict(current_state_dict)

	if saved_args.cascade_training_mode == SEPARATE_PARAMS:
		return model.forward_separate_cascades(near_surface_samples, uniform_samples, prev_cascades_list)
	else:
		return model.forward_cascade(near_surface_samples, uniform_samples, saved_args.num_cascades, csg_model)


# Perform a batched loss computation for all permutations of pruning one primitive.
def _compute_pruned_losses(primitive_distances, csg_commands, target_distances, kept_prims, prune_candidates, loss_func):
	# One full reconstruction plus a reconstruction with each primitive in `prune_candidates` omitted.
	num_permutations = len(prune_candidates) + 1
	# Tensor of max value SDF distances for primitives to be applied to.
	distances = torch.full((num_permutations, target_distances.size(-1)), MAX_SDF_VALUE, device=target_distances.device)

	# Iterate through all primitives to build the SDF point cloud for all permutations.
	for index in kept_prims:
		# Boolean mask determines which primitives to add to the current reconstruction.
		primitive_mask = torch.ones(num_permutations, 1, dtype=torch.bool, device=target_distances.device)

		# Omit one primitive per loop. Add 1 to the index so that the first row represents a full reconstruction with all primitives.
		if index in prune_candidates:
			primitive_mask[prune_candidates.index(index) + 1] = False

		# Apply a primitive operation for all permutations in `distances` at once.
		combined_distances = CSGModel.apply_operation(distances, primitive_distances[index], csg_commands[index], training=False)
		distances = torch.where(primitive_mask, combined_distances, distances)

	# Compute losses in one batch.
	losses = loss_func(target_distances.expand_as(distances), distances).mean(dim=-1)

	# The first tuple element is the float loss for all primitives in `kept_prims`.
	# The second tuple element is the list of losses for each permutation of a single pruned primitive.
	return (losses[0], losses[1:])


# Remove primitives from a CSG reconstruction that don't contribute to the loss.
def prune_csg_model(csg_model, target_samples, loss_metric):
	target_points = target_samples[..., :3]
	target_distances = target_samples[..., 3]
	primitive_distances = []

	# Sample the output CSG model and save distances to each separate primitive without operations applied.
	CSGModel.sample_csg_commands(target_points, csg_model.csg_commands, out_primitive_samples=primitive_distances, training=False)

	# Instantiate the loss function used for training. This is the metric used to prune primitives.
	loss_func = ReconstructionLoss(loss_metric).loss_func
	# Indices of primitives that have not been pruned (omitted.)
	kept_prims = list(range(csg_model.num_commands))

	changed = True

	while changed:
		changed = False
		# Primitives to test for pruning. Order is reversed so primitives predicted latest are pruned first.
		prune_candidates = list(reversed(kept_prims))

		while prune_candidates and len(kept_prims) > 1:
			# Compute the loss for the full reconstruction of `kept_prims`, and a loss for each primitive in `prune_candidates` omitted.
			(current_loss, candidate_losses_list) = _compute_pruned_losses(primitive_distances, csg_model.csg_commands, target_distances, kept_prims, prune_candidates, loss_func)
			# List of primitives that would improve reconstruction loss if pruned.
			improved_prune_list = (candidate_losses_list <= current_loss).tolist()

			# The pruning is complete once removing any of the primitives stops improving the loss.
			if True not in improved_prune_list:
				break

			# If valid pruning candidates are found, remove the first primitive that improves loss when omitted.
			first_accepted = improved_prune_list.index(True)
			kept_prims.remove(prune_candidates[first_accepted])
			prune_candidates = prune_candidates[first_accepted + 1:]
			changed = True

	# Update the CSG model with the newly filtered primitives and commands.
	kept_commands = []

	for index in kept_prims:
		kept_commands.append(csg_model.csg_commands[index])

	csg_model.csg_commands = kept_commands
	csg_model.num_commands = len(kept_commands)
	return csg_model


# Increase the minimum primitive sizes to ensure they are captured by the remesh resolution.
def apply_dynamic_min_scale(csg_model, recon_resolution):
	voxel_size = abs(MAX_BOUND - MIN_BOUND) / recon_resolution
	min_scale = math.sqrt(3) * voxel_size / 2

	for command in csg_model.csg_commands:
		operation = command['operation weights'].argmax().item()

		if CSGModel.operation_functions[operation] is add_sdf:
			command['scales'] = command['scales'].clamp(min=min_scale)

	return csg_model


# Optimize trained model on a single input shape sample.
def test_time_optimize(model, input_file, args, saved_args, device, near_surface_samples, uniform_samples, surface_points):
	# Configure model to train on one input sample.
	file_rel_path = os.path.relpath(input_file, os.path.join(args.input_file, SURFACE_FOLDER))
	loss_samples = torch.from_numpy(np.load(os.path.join(args.input_file, UNIFORM_FOLDER, file_rel_path))).unsqueeze(0).to(device)
	loss_func = Loss(saved_args.loss_metric, loss_samples.size(1) // NEAR_SURFACE_SAMPLE_FACTOR, saved_args.num_prims, saved_args.spread_loss_weight, saved_args.clamp_dist, saved_args.excess_loss_weight, saved_args.loss_sampling_method, saved_args.surface_uniform_ratio, saved_args.residual_only_training, saved_args.local_loss_weight, saved_args.local_loss_dist)
	data_sample = (uniform_samples, uniform_samples, near_surface_samples, loss_samples, surface_points[:, :saved_args.num_val_acc_points], None, None)
	# Repeat the input sample to provide the model more training steps.
	data_sample = [data_sample] * args.test_time_optimize

	# Copy, train, and return the optimized model.
	model = copy.deepcopy(model)
	TrainStep.initialize(model, loss_func, saved_args.enable_amp, saved_args.residual_only_training)
	train_one_epoch(model, init_optimizer(model, 1e-4), torch.amp.GradScaler(enabled=saved_args.enable_amp), data_sample, saved_args.num_cascades, saved_args, device, 'Test Time Optimization')

	return model.eval()


def construct_csg_model(model, input_file, args, saved_args, device, init_model_state_dict=None, prev_cascades_list=None):
	if str(input_file).endswith('.npy'):
		target_mesh, uniform_samples, near_surface_samples, surface_points = load_dataset_samples(args.input_file, input_file, saved_args, args.num_acc_points, device)

		# Fine tune the model by training on the input sample when enabled.
		if args.test_time_optimize:
			model = test_time_optimize(model, input_file, args, saved_args, device, near_surface_samples, uniform_samples, surface_points)

			# Save the test time trained model to disk when configured.
			if args.export_model_params:
				save_model(model, saved_args, None, None, args.export_model_params)
	else:
		target_mesh, uniform_samples, near_surface_samples, surface_points = load_mesh_and_samples(input_file, saved_args, args.num_acc_points, device)

	with torch.no_grad():
		csg_model = model_inference(model, saved_args, init_model_state_dict, prev_cascades_list, near_surface_samples, uniform_samples)

	if not args.no_dynamic_min_scale:
		csg_model = apply_dynamic_min_scale(csg_model, args.recon_resolution)

	if not args.no_prune:
		csg_model = prune_csg_model(csg_model, near_surface_samples, saved_args.loss_metric)

	recon_mesh = csg_to_mesh(csg_model, args.recon_resolution)[0]

	# Pretty print csg commands
	print_csg_commands(csg_model)

	# Print reconstruction loss
	print(f'Reconstruction {saved_args.loss_metric} Loss:')
	print(compute_recon_loss(near_surface_samples, uniform_samples, surface_points, csg_model, saved_args.loss_metric, saved_args.excess_loss_weight))
	print('')

	# Print reconstruction accuracy
	print('Chamfer Distance:')
	print(compute_chamfer_distance_mesh(surface_points, recon_mesh, args.num_acc_points, device))
	print('')

	return (target_mesh, surface_points, recon_mesh, csg_model)


def get_inference_device(device):
	# Assert a single inference device.
	if len(device) > 1:
		print('Reconstruction only supports one device for inference. Select one device or select "None" to automatically select one.')
		exit()

	if len(device) > 0:
		device = device[0]

	return get_device(device, cpu_allowed=True)


def main():
	args = options()
	print('')

	device = get_inference_device(args.device)

	# Run model
	(model, saved_args, init_model_state_dict, prev_cascades_list) = load_model(args.model_params, device, args.num_cascades)

	# View reconstruction
	get_mesh_and_csg_model = lambda input_file: construct_csg_model(model, input_file, args, saved_args, device, init_model_state_dict, prev_cascades_list)
	_window_title = "Reconstruct: " + os.path.basename(args.input_file)

	try:
		viewer = SdfModelViewer("Reconstructed SDF", args.point_size, args.num_view_points, args.input_file, saved_args.sample_dist, get_mesh_and_csg_model, args.recon_resolution)
		await_viewer(viewer)
	except FileNotFoundError as fileError:
		print(fileError)
	except Exception:
		print(traceback.format_exc())


# Wait for the viewer to be closed
def await_viewer(viewer):
	# Catch CTRL+Z force shutdown
	signal.signal(signal.SIGTSTP, lambda _signum, _frame: exit_handler(viewer))

	# Wait for the viewer to be closed
	try:
		while viewer.is_active:
			time.sleep(0.1)
	# Catch CTRL+C force shutdown
	except KeyboardInterrupt:
		print('\nProgram interrupted by keyboard input')
	finally:
		exit_handler(viewer)


# Gracefully close the external viewer and exit the program
def exit_handler(viewer):
	viewer.close_external()

	while viewer.is_active:
		time.sleep(0.1)

	print('\nClearing GPU cache and quitting')
	torch.cuda.empty_cache()
	sys.exit()


if __name__ == '__main__':
	main()
