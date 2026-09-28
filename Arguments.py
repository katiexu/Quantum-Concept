class Arguments:
    def __init__(self, **kwargs): #task, n_qubits, n_layers, fold):
        task = kwargs.get('task', 'MNIST')
        fold = kwargs.get('fold', 1)

        # Qiskit arguments
        self.use_noise_model_train = False
        self.use_noise_model_inference = False
        self.backend_device = 'CPU'

        # self.device     = 'cpu'
        self.device     = 'cuda'
        self.clr        = 0.005
        self.qlr        = 0.01
        self.n          = 3    # 第n层断层
        self.name=None
        self.noise=False

        self.allowed_gates = ['Identity', 'U3', 'data', 'data+U3'] #['Identity', 'RX', 'RY', 'RZ']
        
        self.task      = task
        self.n_qubits   = 6
        self.n_layers = 2
        self.epochs     = 1
        self.batch_size = 256
        self.sampling = 5


        self.exploration = [0.001, 0.002, 0.003]
        
        self.backend    = 'tq'      # 'tq' for TorchQuantum; 'qi' for Qiskit Aer Simulator; 'qml' for PennyLane
        self.digits_of_interest = [0, 1, 2, 3]
        self.train_valid_split_ratio = [0.95, 0.05]
        self.center_crop = 24
        self.resize = 28
        
        if task == 'ecg':
            self.n_qubits = 6
            self.n_layers = 4
            self.represent_n = 3

        if task == ('MNIST_10' or 'FASHION_10'):
            self.n_qubits   = 8
            self.n_layers = 2
            self.represent_n = 1
            
            self.epochs     = 1
            self.batch_size = 256 
            self.sampling = 5
            self.kernel      = 4

            self.base_code = [self.n_layers, 2, 3, 4, 1]
            self.exploration = [0.001, 0.002, 0.003]

            self.backend    = 'tq'            
            self.digits_of_interest = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
           
