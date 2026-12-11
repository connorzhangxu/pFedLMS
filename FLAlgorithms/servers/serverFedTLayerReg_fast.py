"""Legacy client sampling and consensus, with training-only fast clients."""
from FLAlgorithms.servers.serverbase import Server
from FLAlgorithms.servers.serverFedTLayerReg import FedTLayerReg
from FLAlgorithms.users.userFedTLayerReg_fast import UserFedTLayerReg_fast

class FedTLayerReg_fast(FedTLayerReg):

    def __init__(self, args):
        Server.__init__(self, args)
        self.users = []
        for i in range(args.num_users):
            self.users.append(UserFedTLayerReg_fast(args, i, self.train_loaders[i], self.test_loaders[i]))
        self.communication_list = []
        self.args, self.device = (args, args.device)
        self.total_users = len(self.users)
        self.L = None
        self.global_consensus_vectors = None
        self.global_stats = None
        print('Finished creating FedTLayerReg_fast server (legacy protocol, no profiling).')
