import argparse
import numpy as np
import os
import random
import signal
import sys
import torch
import traceback

from datetime import timedelta
from torch.utils.data import Subset

from losses.local_loss import DEFAULT_LOCAL_LOSS_DIST
from losses.reconstruction_loss import ReconstructionLoss
from test import run_test
from wakepy import keep
from utilities.accuracy_metrics import ValMetric
from utilities.constants import INIT_RECON, SEPARATE_PARAMS, SHARED_PARAMS, CASCADE_MODEL_MODES, sampling_methods, TARGET_SAMPLING, UNIFIED_SAMPLING
from utilities.data_processing import create_out_dir, find_file_paths, get_test_set, read_dataset_settings, save_dataset_settings, BEST_MODEL_FILE, LATEST_MODEL_FILE, TEST_RESULTS_FILE
from utilities.data_augmentation import get_augment_parser, RotationAxis
from utilities.device_utils import get_devices
from utilities.train_utils import load_data_splits, load_saved_settings, train, init_training_params
from utilities.training_logger import TrainingLogger


# Parse commandline arguments
def options():
	# Parse and handle Help argument
	help_parser = get_help_parser()
	help_arg, remaining_args = help_parser.parse_known_args()

	if help_arg.help or not remaining_args:
		print_help()
		exit()

	# Parse data settings
	data_parser = get_data_parser()
	args, remaining_args = data_parser.parse_known_args(args=remaining_args)

	# Enforce prerequisites
	if args.resume_training and not args.model_path:
		print('Cannot use the resume_training option without providing the --model_path option')
		exit()

	if args.model_path and getattr(args, 'continue'):
		print('Cannot use both the --model_path and --continue options simultaneously')
		exit()

	if not args.data_dir and not (args.model_path or args.resume_training):
		print('Missing --data_dir option. Either provide --data_dir option or both --model_path and --resume_training')
		exit()

	# Load settings from saved model file
	if args.model_path:
		print('\nLoading Arguments From Model File:')
		print(os.path.abspath(args.model_path))

		# Cache data settings
		data_args = args

		# Load arguments from model file
		torch.serialization.add_safe_globals([argparse.Namespace, Subset, RotationAxis, timedelta])
		args = torch.load(args.model_path, weights_only=True)['args']

		# Restore the original num_cascades for INIT_RECON models before the decrease is applied.
		if args.cascade_training_mode == INIT_RECON:
			args.num_cascades += 1

		# Apply data settings
		for data_arg_name in vars(data_args):
			arg_value = getattr(data_args, data_arg_name)
			setattr(args, data_arg_name, arg_value)

		# Apply training settings
		training_parser = get_training_parser(suppress_default=True)
		testing_parser = get_testing_parser()
		augment_parser = get_online_augment_parser(suppress_default=True)
		args, remaining_args = training_parser.parse_known_args(args=remaining_args, namespace=args)
		args, remaining_args = testing_parser.parse_known_args(args=remaining_args, namespace=args)
		args, _unused_args = augment_parser.parse_known_args(args=remaining_args, namespace=args)

	# Parse remaining arguments
	else:
		model_parser = get_model_parser()
		training_parser = get_training_parser()
		testing_parser = get_testing_parser()
		augment_parser = get_online_augment_parser()
		args, remaining_args = model_parser.parse_known_args(args=remaining_args, namespace=args)
		args, remaining_args = training_parser.parse_known_args(args=remaining_args, namespace=args)
		args, remaining_args = testing_parser.parse_known_args(args=remaining_args, namespace=args)
		augment_parser.parse_args(args=remaining_args, namespace=args)


	# Expand paths
	args.data_dir = os.path.abspath(args.data_dir) if args.data_dir else None
	args.model_path = os.path.abspath(args.model_path) if args.model_path else None
	args.supervisor_model_path = os.path.abspath(args.supervisor_model_path) if args.supervisor_model_path else None
	args.test_set_path = os.path.abspath(args.test_set_path) if args.test_set_path else None
	args.mesh_data_dir = os.path.abspath(args.mesh_data_dir) if args.mesh_data_dir else None
	args.output_dir = os.path.abspath(args.output_dir)

	# Enforce testing prerequisites
	if args.test and not args.mesh_data_dir:
		print('Cannot use the --test option without providing the --mesh_data_dir option')
		exit()

	# Validate data split.
	if not any(args.data_split):
		print('All data split percentages are 0.0. Provide positive float values that add to 1.')
		exit()

	# Normalize data splits to remove negative values and ensure they sum to 1.
	total = sum(abs(x) for x in args.data_split)
	args.data_split = [abs(x) / total for x in args.data_split]

	# Retrieve loss metric
	args.loss_metric = parse_arg_choice(args.loss_metric)
	args.val_metric = parse_arg_choice(getattr(args, 'val_metric', ValMetric.IOU))

	# Retrieve sampling methods
	args.loss_sampling_method = parse_arg_choice(args.loss_sampling_method)
	args.input_sampling_method = parse_arg_choice(args.input_sampling_method)

	# Retrieve cascade training mode
	args.cascade_training_mode = parse_arg_choice(args.cascade_training_mode)

	# Enforce no_extended_input settings when training on the residual only.
	if args.residual_only_training:
		args.no_extended_input = True
		args.no_blending = True

	# Configure subtract operation
	if args.disable_sub_operation or args.schedule_sub_weight:
		args.sub_weight = 0
	else:
		args.sub_weight = 1

	# Configure cascade scheduling
	if args.cascade_schedule_epochs <= 0:
		args.no_schedule_cascades = True

	# Disable cascade scheduling when separate model parameters are used for each cascade.
	if args.cascade_training_mode == SEPARATE_PARAMS:
		args.no_schedule_cascades = True

	# Disable batch normalization when sharing parameters between cascades. Batches should not be normalized across cascades.
	if args.cascade_training_mode == SHARED_PARAMS:
		args.no_batch_norm = True

	# When using the INIT_RECON training mode, decrease num_cascades to account for the separately trained initial model.
	if args.cascade_training_mode == INIT_RECON:
		args.num_cascades = max(args.num_cascades - 1, 0)

	# Print arguments
	print('\nArguments:')
	print('----------')

	for arg_name in vars(args):
		print('{0:20} - {1}'.format(arg_name, getattr(args, arg_name)))

	return args


# Parse an nargs type argument. Return None if no choise was selected, otherwise unwrap the argument.
def parse_arg_choice(arg):
	# Arguments loaded from a saved model file are already unwrapped.
	if not isinstance(arg, list):
		return arg

	return arg[0] if len(arg) > 0 else None

def print_help():
	parsers = [get_data_parser(), get_model_parser(), get_training_parser(), get_testing_parser(), get_online_augment_parser()]

	for parser in parsers:
		print('\n')
		parser.print_help()


def get_help_parser():
	help_parser = argparse.ArgumentParser(add_help=False)
	help_parser.add_argument('-h', '--help', default=False, action='store_true', help='Print help text')

	return help_parser


def get_data_parser():
	data_parser = argparse.ArgumentParser(add_help=False, usage=argparse.SUPPRESS, allow_abbrev=False)
	data_group = data_parser.add_argument_group('DATA SETTINGS')

	data_group.add_argument('--data_dir', type=str, help='Parent directory of the SDF Dataset (data in subdirectories is included). Required unless the --model_path and --resume_training options are provided')
	data_group.add_argument('--sub_dir', type=str, help='A subdirectory of of the parent SDF dataset to train on. The subdirectory must be present in the nea-surface, surface, and uniform directories.')
	data_group.add_argument('--data_split', nargs=3, type=float, default=[0.8, 0.1, 0.1], help='Percentage of data to use for training, validation, and testing respectively. Inputs should be positive floats that add to 1.0.')
	data_group.add_argument('--output_dir', type=str, default='./output', help='Output directory for checkpoints, trained model, and augmented dataset')
	data_group.add_argument('--experiment_folder', type=str, help='Optional folder name for the training output. When not specified, an experiment name is auto-generated from arguments.')
	data_group.add_argument('--model_path', type=str, default='', help='Load parameters and settings from saved model file. Provided arguments overwrite all the saved arguments except for network model settings')
	data_group.add_argument('--resume_training', default=False, action='store_true', help='If a model path is supplied, resume training of the model with the original training data')
	data_group.add_argument('--test_set_path', type=str, help='Text file containing names of samples reserved for the test set. The remaining samples in the dataset are split between the training and validation sets.')
	data_group.add_argument('--overwrite', default=False, action='store_true', help='Overwrite existing files in output directory')
	data_group.add_argument('--continue', default=False, action='store_true', help='Resume training if the output directory exists. model_path is inferred from arguments and resume_training and overwrite are set to true.')

	return data_parser


def get_model_parser():
	model_parser = argparse.ArgumentParser(add_help=False, usage=argparse.SUPPRESS, allow_abbrev=False)
	model_group = model_parser.add_argument_group('MODEL SETTINGS')

	# Model settings
	model_group.add_argument('--num_input_points', type=int, default=1024, help='Number of points to use from each input sample (Memory requirement scales linearly with num_input_points)')
	model_group.add_argument('--num_loss_points', type=int, default=2048, help='Number of points to use when computing the loss')
	model_group.add_argument('--num_val_acc_points', type=int, default=1024, help='Number of points to use when computing validation metrics')
	model_group.add_argument('--val_sample_dist', type=float, default=0.01, help='Maximum distance tolerance of approximate surface samples when computing validation metrics.')
	model_group.add_argument('--num_prims', type=int, default=3, help='Number of primitives to generate before backpropagating (Memory requirement scales with num_prims)')
	model_group.add_argument('--num_cascades', type=int, default=1, help='Number of refinement passes before back-propagating (Total generated primitives = num_prims * num_cascades)')
	model_group.add_argument('--max_sub_prims', type=int, default=None, help='Maximum number of primitives that can be subtracted each cascade. Set to None to remove the limit. Only applies when --disable_sub_operation is disabled.')
	model_group.add_argument('--no_extended_input', default=False, action='store_true', help='Exclude the additional volume parameters from the model input.')
	model_group.add_argument('--no_blending', default=False, action='store_true', help='Disable primitive blending. Blending only applies to the add operation.')
	model_group.add_argument('--no_roundness', default=False, action='store_true', help='Disable primitive rounding')
	model_group.add_argument('--no_extended_pooling', default=False, action='store_true', help='Disable the Mean Pool and TopK-Mean Pool operations in the POintNet encoder. Only Max Pool will be applied.')
	model_group.add_argument('--no_batch_norm', default=False, action='store_true', help='Disable batch normalization. Only applies when using SEPARATE training mode.')
	model_group.add_argument('--loss_sampling_method', type=str.upper, default=[UNIFIED_SAMPLING], choices=sampling_methods, nargs=1, help="TARGET_SAMPLING samples loss points from only the target shape and UNIFIED_SAMPLING samples from both target and output reconstruction shapes.")
	model_group.add_argument('--input_sampling_method', type=str.upper, default=[TARGET_SAMPLING], choices=sampling_methods, nargs=1, help="TARGET_SAMPLING generates input points from only the target shape and UNIFIED_SAMPLING generates from both target and initial reconstruction shapes.")
	model_group.add_argument('--surface_uniform_ratio', type=float, default=0.0, help='Percentage of near-surface samples to select. 0 for only near-surface samples and 1 for only uniform samples')
	model_group.add_argument('--encoder_layers', nargs='+', type=int, default=[64, 128, 1024], help='List of hidden layers to add to the encoder network')
	model_group.add_argument('--encoder_trans_conv_layers', nargs='+', type=int, default=[64, 128, 1024], help='List of hidden convolutional layers of the encoder transformation sub-network.')
	model_group.add_argument('--encoder_trans_fc_layers', nargs='+', type=int, default=[512, 256], help='List of hidden fully-connected layers of the encoder transformation sub-network.')
	model_group.add_argument('--prim_decoder_layers', nargs='+', type=int, default=[1024, 512], help='List of hidden layers to add to the primitive feature decoder that outputs a primitive feature vector.')
	model_group.add_argument('--regressor_layers', nargs='+', type=int, default=[128, 64], help='List of hidden layers to add to each regressor network decoding the primitive attributes.')

	return model_parser


def get_training_parser(suppress_default=False):
	argument_default = argparse.SUPPRESS if suppress_default else None
	training_parser = argparse.ArgumentParser(add_help=False, usage=argparse.SUPPRESS, argument_default=argument_default, allow_abbrev=False)
	training_group = training_parser.add_argument_group('TRAINING SETTINGS')

	# Training settings
	training_group.add_argument('--batch_size', type=int, default=32, help='Mini-batch size. When set to 1, batch normalization is disabled')
	training_group.add_argument('--keep_last_batch', default=False, action='store_true', help='Train on remaining data samples at the end of each epoch')
	training_group.add_argument('--max_epochs', type=int, default=2000, help='Maximum number of epochs to train')
	training_group.add_argument('--loss_metric', type=str.upper, default=[ReconstructionLoss.L1_LOSS_FUNC], choices=ReconstructionLoss.loss_metrics, nargs=1, help='Reconstruction loss metric to use when training')
	training_group.add_argument('--val_metric', type=str.upper, default=[ValMetric.IOU], choices=ValMetric.ALL_METRICS, nargs=1, help='Runtime validation metric for learning rate scheduling and early stopping.')
	training_group.add_argument('--excess_loss_weight', type=float, default=1.0, help='Weight applied to the loss for samples in the excess region. Set to None or 1.0 for unweighted behavior. Does not apply to chamfer distance loss.')
	training_group.add_argument('--spread_loss_weight', type=float, default=None, help='Weight applied to the spread loss pushing new primitives away from the initial reconstruction primitives. Set to None or 0.0 to disable.')
	training_group.add_argument('--local_loss_weight', type=float, default=None, help='Weight applied to the local loss measuring the reconstruction loss local to each predicted primitive. Does not apply to chamfer distance loss or when residual_only_training is set. Set to None or 0.0 to disable.')
	training_group.add_argument('--local_loss_dist', type=float, default=DEFAULT_LOCAL_LOSS_DIST, help='Variable controlling how strongly loss samples further away from the generated primitives affect the local loss. Value should be between 0.02 and 0.1.')
	training_group.add_argument('--clamp_dist', type=float, default=None, help='Restrict the loss computation to a maximum specified distance from the target shape. Default is None, disabling clamp.')
	training_group.add_argument('--cascade_training_mode', type=str.upper, default=[SEPARATE_PARAMS], choices=CASCADE_MODEL_MODES, nargs=1, help='SHARED mode uses the same model parameters for all cascades while the SEPARATE mode retrains the model parameters on each cascades.')
	training_group.add_argument('--backprop_all_cascades', default=False, action='store_true', help='When disabled, backpropagate through each cascade separately. When enabled, backpropagate through all cascades. Enabling the setting uses more GPU memory but gives the model more context. Not applicable when `cascade_training_mode` is set to SEPARATE.')
	training_group.add_argument('--disable-training-cache', default=False, action='store_true', help='Disable the cascade cache for Separate Parameters training. This will increase training time for Separate Parameters. Other training modes are not affected.')
	training_group.add_argument('--residual_only_training', default=False, action='store_true', help='Only input and train on the target shape minus the initial reconstruction. no_extended_input is enabled. no_blending is enabled. Intended for use with SHARED parameter training mode.')
	training_group.add_argument('--feature_vec_noise', type=float, default=0.0, help='Amount of gaussian noise to add to the latent vector before training the decoder. Useful for preventing shared weight refinement cascades from converging on identical outputs. Set to 0.0 for no noise, 1.0 for one standard deviation of noise, ect.')
	training_group.add_argument('--init_recon_noise', type=float, default=0.0, help='Amount of gaussian noise to add to the primitives of the initial reconstruction CSG Model before training. Only applied when using a cascading training such as INIT_RECON or SHARED.')
	training_group.add_argument('--prim_dropout_percent', type=float, default=None, help='Percentage of primitives to drop out from the initial reconstruction when in SHARED or INIT_RECON training modes. Set to None or 0 to disable.')
	training_group.add_argument('--supervisor_model_path', type=str, default='', help='Model for generating initial reconstruction input data. Only applied when training with SHARED parameters. The number of primitives generated per cascade by the supervisor should match the model being trained. Intended for testing purposes.')
	training_group.add_argument('--init_lr', type=float, default=0.001, help='Initial learning rate')
	training_group.add_argument('--lr_factor', type=float, default=0.1, help='Learning rate reduction factor')
	training_group.add_argument('--lr_patience', type=int, default=20, help='Number of training epochs without improvement before the learning rate is adjusted')
	training_group.add_argument('--lr_threshold', type=float, default=0.01, help='Minimum recognized percentage of improvement over previous loss')
	training_group.add_argument('--early_stop_patience', type=int, default=40, help='Number of training epochs without improvement before training terminates')
	training_group.add_argument('--early_stop_threshold', type=float, default=0.01, help='Minimum recognized percentage of improvement over previous loss')
	training_group.add_argument('--disable_sub_operation', default=False, action='store_true', help='Disable the subtract operation by setting the weight to 0')
	training_group.add_argument('--schedule_sub_weight', default=False, action='store_true', help='Start the subtract operation weight at 0 and gradually increase it to 1')
	training_group.add_argument('--sub_schedule_start_epoch', type=int, default=10, help='Epoch to start the subtract operation weight scheduler')
	training_group.add_argument('--sub_schedule_end_epoch', type=int, default=30, help='Epoch to complete the subtract operation weight scheduler')
	training_group.add_argument('--no_schedule_cascades', default=False, action='store_true', help='Begin training with all refinement iterations enabled rather than progressively added with a scheduler. Not applicable when `cascade_training_mode` is set to SEPARATE.')
	training_group.add_argument('--cascade_schedule_epochs', type=int, default=10, help='Number of epochs to train before adding a new refinement iteration. Not applicable when `cascade_training_mode` is set to SEPARATE.')
	training_group.add_argument('--checkpoint_freq', type=int, default=10, help='Number of epochs to train for before saving model parameters')
	training_group.add_argument('--device', type=str.lower, default=[], nargs='*', help='Select one or more training devices. The first device is used for storing the network model. CPU and GPU devices cannot be mixed. Select "all" to use all available cuda devices.')
	training_group.add_argument('--enable_amp', default=False, action='store_true', help='Enable Automatic Mixed Precision')
	training_group.add_argument('--seed', type=int, default=None, help='PRNG seed supplied to make training results deterministic and comparable.')

	return training_parser


def get_testing_parser():
	testing_parser = argparse.ArgumentParser(add_help=False, usage=argparse.SUPPRESS, allow_abbrev=False)
	testing_group = testing_parser.add_argument_group('TESTING SETTINGS')

	# Testing settings
	testing_group.add_argument('--test', default=False, action='store_true', help='Once training completes, test the best model using the test set. Requires the --mesh_data_dir option.')
	testing_group.add_argument('--mesh_data_dir', type=str, help='Path to the root directory containing the mesh files referenced by the saved test set file.')
	testing_group.add_argument('--num_test_acc_points', type=int, default=10000, help='Number of points to use when computing accuracy.')
	testing_group.add_argument('--test_recon_resolution', type=int, default=512, help='Voxel resolution to use for the marching cubes algorithm when computing accuracy.')

	return testing_parser


def get_online_augment_parser(suppress_default=False):
	return get_augment_parser('ONLINE AUGMENT SETTINGS', suppress_default)


# Set model_path, resume_training, and overwrite options if continue option is provided
def process_continue(args):
	if getattr(args, 'continue'):
		# Get output directory from argumnets
		(args.output_dir, args.checkpoint_dir, args.cascade_models_dir) = create_out_dir(args, exist_ok=True)

		# Check that the directory exists
		if not os.path.exists(args.output_dir):
			print(f'Output directory does not exist in expected location: {args.output_dir}')
			exit()

		latest_model_path = os.path.join(args.output_dir, LATEST_MODEL_FILE)

		# Check that the model file exists
		if not os.path.isfile(latest_model_path):
			print(f'Model parameter file does not exist in expected location: {latest_model_path}')
			exit()

		args.model_path = latest_model_path
		args.resume_training = True
		args.overwrite = True


# Initialize output directories and training split
def init_output(args, saved_settings_dict=None):
	# Load settings from file if resuming training. Otherwise, initialize output directories and training split
	if args.resume_training:
		args.data_dir = saved_settings_dict['data_dir']
		args.output_dir = saved_settings_dict['output_dir']
		data_splits = saved_settings_dict['data_splits']
		training_results = saved_settings_dict['training_results']
		training_logger = TrainingLogger(args.output_dir, 'training_results', args.loss_metric, args.val_metric, training_results)
	else:
		(args.output_dir, args.checkpoint_dir, args.cascade_models_dir) = create_out_dir(args)
		data_splits = load_data_splits(args, args.data_split, args.test_set_path)
		training_logger = TrainingLogger(args.output_dir, 'training_results', args.loss_metric, args.val_metric)

	return (data_splits, training_logger)


def main():
	args = options()
	print('')

	# Apply supplied seed when available.
	if getattr(args, 'seed', None) is not None:
		torch.manual_seed(args.seed)
		random.seed(args.seed)
		np.random.seed(args.seed)

	# Parse devices. The first device is used for for storing the network model.
	devices = get_devices(args.device, cpu_allowed=True)
	device = devices[0]

	# Disable batch norm for SGD. Each device must receive at least two samples from its batch split.
	args.no_batch_norm = True if args.batch_size < 2 * len(devices) else args.no_batch_norm

	# Initialize options and output
	process_continue(args)
	saved_settings_dict, model_params = load_saved_settings(args.model_path)
	data_splits, training_logger = init_output(args, saved_settings_dict)

	# Read settings from dataset
	dataset_settings = read_dataset_settings(args.data_dir)
	args.sample_dist = dataset_settings['sample_dist']
	args.dataset_num_sdf_samples = dataset_settings['num_sdf_samples']
	args.dataset_num_surface_samples = dataset_settings['num_surface_samples']

	# Save settings to file
	save_dataset_settings(args.output_dir, args.__dict__)
	print('')

	# Train model
	training_params = init_training_params(training_logger, data_splits, args, devices, model_params)
	train(*training_params, training_logger, data_splits, args, device, saved_settings_dict)

	# Test model
	if args.test:
		print('')
		print('Testing Model...')
		torch.cuda.empty_cache()

		model_params_path = os.path.join(args.output_dir, BEST_MODEL_FILE)
		result_file_path = os.path.join(args.output_dir, TEST_RESULTS_FILE)
		test_set_paths = find_file_paths(args.mesh_data_dir, get_test_set(args.output_dir))
		run_test(model_params_path, args.num_test_acc_points, args.num_cascades, args.test_recon_resolution, devices, test_set_paths, result_file_path)


if __name__ == '__main__':
	def exit_handler():
		print('\nClearing GPU cache and quitting')
		torch.cuda.empty_cache()
		sys.exit()

	# Catch CTRL+Z force shutdown
	signal.signal(signal.SIGTSTP, lambda _signum, _frame: exit_handler())

	try:
		with keep.running():
			main()
	# Catch CTRL+C force shutdown
	except KeyboardInterrupt:
		print('\nProgram interrupted by keyboard input')
	except Exception:
		print(traceback.format_exc())
	finally:
		exit_handler()
