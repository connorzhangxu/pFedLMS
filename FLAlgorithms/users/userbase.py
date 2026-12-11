import copy

class User:
    """
    Base class for users in federated learning.
    """

    def __init__(self, args, id, train_data, test_data):
        self.device = args.device
        self.model = copy.deepcopy(args.model[0])
        self.id = id
        self.learning_rate = args.learning_rate
        self.local_epochs = args.local_epochs
        self.sparsity = 1
        self.trainloader = train_data
        self.testloader = test_data
        self.train_samples = len(self.trainloader.dataset)
        self.iter_trainloader = iter(self.trainloader)
        # Preserve iterator initialization: it consumes RNG in the legacy path.
        self.iter_testloader = iter(self.testloader)


    def get_next_train_batch(self):
        try:
            X, y = next(self.iter_trainloader)
        except StopIteration:
            self.iter_trainloader = iter(self.trainloader)
            X, y = next(self.iter_trainloader)
        return (X.to(self.device), y.to(self.device))
