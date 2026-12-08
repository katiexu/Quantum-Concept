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

        # [MOD] Per-task settings, selected by the entry script:
        #   seer_tq.py   -> Arguments(task='SEER')
        #   mnist8_tq.py -> Arguments(task='MNIST8')
        # Each block holds the model structure, the device and the experiment hyper-parameters.
        if task == 'SEER':
            # Model structure (previously the SEER_TASK dict in seer_tq.py).
            self.option     = 'mix_reg'
            self.n_qubits   = 6
            self.n_layers   = 3
            self.backend    = 'tq'
            self.input_dim  = 26      # tabular features (grade column removed)
            self.n_classes  = 2       # dies / survives
            # Device for training and analysis: 'cpu' or 'cuda' (falls back to cpu if unavailable).
            self.device     = 'cpu'
            # Experiment hyper-parameters (previously hard-coded in seer_tq.py).
            self.n_epochs          = 50
            self.patience          = 15
            self.concept_layer     = 1    # cut after this layer (0-based); later layers form the tail
            self.pullback_top_n    = 8    # size of the concept basis
            self.concept_set_size  = 250  # positives (= negatives) per concept
            self.n_circuits        = 10   # circuits generated in random_circuits.json
            self.n_circuits_used   = 1    # only the first k circuits are trained / analysed

        if task == 'MNIST8':
            # Model structure: 8-class MNIST (digits 0-7) on 8 qubits.
            self.option     = 'mix_reg'
            self.n_qubits   = 8
            self.n_layers   = 3
            self.backend    = 'tq'
            self.input_dim  = 28 * 28  # flattened image -> Linear(784, 4 * n_qubits)
            self.n_classes  = 8
            self.digits_of_interest = [0, 1, 2, 3, 4, 5, 6, 7]
            # Device for training and analysis: 'cpu' or 'cuda' (falls back to cpu if unavailable).
            self.device     = 'cuda'
            # Experiment hyper-parameters.
            self.batch_size        = 120  # as in CARs_original
            self.n_epochs          = 50
            self.patience          = 15
            self.concept_layer     = 1
            self.pullback_top_n    = 8
            self.concept_set_size  = 200  # as in CARs_original
            self.n_circuits        = 10
            self.n_circuits_used   = 1
            # Concepts from CARs_original, restricted to digits 0-7.
            self.concept_to_class = {
                'Loop': [0, 2, 6],
                'Vertical Line': [1, 4, 7],
                'Horizontal Line': [4, 5, 7],
                'Curvature': [0, 2, 3, 5, 6],
            }
        # [MOD END]
           
