import numpy as np
import copy
from data.dataset_utils import get_dataloader_PFL

class Server:

    def __init__(self, args):
        self.dataset = args.dataset
        self.result_dataset = f"So2Sat_{getattr(args, 'so2sat_mode', 'fusion')}" if args.dataset == 'So2Sat' else args.dataset
        if args.dataset == 'So2Sat':
            from data.so2sat import input_channels
            mode = getattr(args, 'so2sat_mode', 'fusion')
            self.so2sat_config = dict(mode=mode, input_channels=input_channels(mode), fusion='input_channel_concatenation' if mode == 'fusion' else None, sar_transform='sign(x)*log1p(abs(x))' if mode != 'optical' else None, optical_transform='native_reflectance' if mode != 'sar' else None, channel_order='sen1_then_sen2' if mode == 'fusion' else mode, split='pooled_official_train_test_dirichlet_client_75_25')
        self.num_glob_iters = args.num_global_iters
        self.model = copy.deepcopy(args.model[0])
        self.users = []
        self.selected_users = []
        self.num_users = args.num_users
        self.frac = args.frac
        self.algorithm = args.algorithm
        self.rs_train_acc, self.rs_train_loss, self.rs_glob_acc = ([], [], [])
        self.train_loaders, self.test_loaders, _ = get_dataloader_PFL(dataset_name=args.dataset, n_users=args.num_users, batch_size=args.batch_size, alpha=args.alpha, seed=args.seed, so2sat_mode=getattr(args, 'so2sat_mode', 'fusion'))

    def select_users(self, round, num_users):
        """Select clients uniformly without replacement; retain legacy sampling."""
        if num_users == len(self.users):
            print('All users are selected')
            return self.users
        num_users = min(num_users, len(self.users))
        return np.random.choice(self.users, num_users, replace=False)

