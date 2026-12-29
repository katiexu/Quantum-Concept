# [ORIG] The original mixed-task settings are retained for comparison; new task-specific
# [ORIG] settings below make model and experiment parameters explicit.
# [ORIG] class Arguments:
# [ORIG]     def __init__(self, **kwargs):
# [ORIG]         task = kwargs.get('task', 'MNIST')
# [ORIG]         fold = kwargs.get('fold', 1)
# [ORIG]         self.use_noise_model_train = False
# [ORIG]         self.use_noise_model_inference = False
# [ORIG]         self.backend_device = 'CPU'
# [ORIG]         self.device = 'cuda'
# [ORIG]         self.clr = 0.005
# [ORIG]         self.qlr = 0.01
# [ORIG]         self.n = 3
# [ORIG]         self.name = None
# [ORIG]         self.noise = False
# [ORIG]         self.allowed_gates = ['Identity', 'U3', 'data', 'data+U3']
# [ORIG]         self.task = task
# [ORIG]         self.n_qubits = 6
# [ORIG]         self.n_layers = 2
# [ORIG]         self.epochs = 1
# [ORIG]         self.batch_size = 256
# [ORIG]         self.sampling = 5
# [ORIG]         self.exploration = [0.001, 0.002, 0.003]
# [ORIG]         self.backend = 'tq'
# [ORIG]         self.digits_of_interest = [0, 1, 2, 3]
# [ORIG]         self.train_valid_split_ratio = [0.95, 0.05]
# [ORIG]         self.center_crop = 24
# [ORIG]         self.resize = 28
# [ORIG]         if task == 'ecg':
# [ORIG]             self.n_qubits = 6
# [ORIG]             self.n_layers = 4
# [ORIG]             self.represent_n = 3
# [ORIG]         if task == ('MNIST_10' or 'FASHION_10'):
# [ORIG]             self.n_qubits = 8
# [ORIG]             self.n_layers = 2
# [ORIG]             self.represent_n = 1
# [ORIG]             self.epochs = 1
# [ORIG]             self.batch_size = 256
# [ORIG]             self.sampling = 5
# [ORIG]             self.kernel = 4
# [ORIG]             self.base_code = [self.n_layers, 2, 3, 4, 1]
# [ORIG]             self.exploration = [0.001, 0.002, 0.003]
# [ORIG]             self.backend = 'tq'
# [ORIG]             self.digits_of_interest = list(range(10))


class Arguments:
    # [MOD] Select a named task preset and allow its circuit dimensions to be overridden.
    def __init__(self, **kwargs):
        task = str(kwargs.get("task", "MNIST10")).upper()
        fold = int(kwargs.get("fold", 1))
        self.task = task
        self.fold = fold

        self.use_noise_model_train = False
        self.use_noise_model_inference = False
        self.backend_device = "CPU"
        self.device = kwargs.get("device", "cuda")
        self.clr = 0.005
        self.qlr = 0.01
        self.n = 3
        self.name = None
        self.noise = False
        self.allowed_gates = ["Identity", "U3", "data", "data+U3"]
        self.backend = "tq"
        self.epochs = 1
        self.batch_size = 120
        self.sampling = 5
        self.exploration = [0.001, 0.002, 0.003]
        self.center_crop = 24
        self.resize = 28
        self.split_seed = 42
        self.validation_size = 10000
        self.n_epochs = 50
        self.patience = 15
        self.learning_rate = 1e-3
        self.n_circuits = 10
        self.n_circuits_used = 1
        self.pullback_top_n = 8
        self.concept_set_size = 200
        self.concept_layer = 0
        self.adv_n_steps = 100
        self.adv_eps = 0.1
        self.adv_proportions = [0, 0.05, 0.1, 0.2, 0.5, 0.7, 1]

        if task == "SEER":
            self.n_qubits = int(kwargs.get("n_qubits", 6))
            self.n_layers = int(kwargs.get("n_layers", 3))
            self.input_dim = 26
            self.n_classes = 2
            self.batch_size = 500
            self.concept_set_size = 250
            self.concept_layer = int(kwargs.get("concept_layer", self.n_layers - 2))
            self.device = kwargs.get("device", "cpu")
        elif task in {"MNIST10", "MNIST_10"}:
            self.task = "MNIST10"
            self.n_qubits = int(kwargs.get("n_qubits", 10))
            self.n_layers = int(kwargs.get("n_layers", 4))
            self.input_dim = 784
            self.digits_of_interest = list(kwargs.get("digits_of_interest", range(10)))
            self.batch_size = int(kwargs.get("batch_size", 120))
            self.device = kwargs.get("device", "cuda")
            self.concept_to_class = {
                "Loop": [0, 2, 6, 8, 9],
                "Vertical Line": [1, 4, 7],
                "Horizontal Line": [4, 5, 7],
                "Curvature": [0, 2, 3, 5, 6, 8, 9],
            }
            self.concept_layer = int(kwargs.get("concept_layer", self.n_layers - 2))
        elif task == "MNIST8":
            self.n_qubits = int(kwargs.get("n_qubits", 8))
            self.n_layers = int(kwargs.get("n_layers", 3))
            self.input_dim = 784
            self.digits_of_interest = list(kwargs.get("digits_of_interest", range(8)))
            self.batch_size = int(kwargs.get("batch_size", 120))
            self.device = kwargs.get("device", "cuda")
            self.concept_to_class = {
                "Loop": [0, 2, 6],
                "Vertical Line": [1, 4, 7],
                "Horizontal Line": [4, 5, 7],
                "Curvature": [0, 2, 3, 5, 6],
            }
            self.concept_layer = int(kwargs.get("concept_layer", self.n_layers - 2))
        elif task == "ECG":
            self.n_qubits = int(kwargs.get("n_qubits", 6))
            self.n_layers = int(kwargs.get("n_layers", 4))
            self.input_dim = int(kwargs.get("input_dim", 26))
            self.n_classes = int(kwargs.get("n_classes", 2))
            self.represent_n = 3
        else:
            raise ValueError(f"Unsupported task preset: {task}")

        if self.task.startswith("MNIST"):
            self.n_classes = len(self.digits_of_interest)
            self.concept_to_class = {
                name: [digit for digit in values if digit in self.digits_of_interest]
                for name, values in self.concept_to_class.items()
            }
        self.concept_layer = max(0, min(int(self.concept_layer), self.n_layers - 1))
        # [MOD] Keep the classical MNIST comparison architecture configurable without changing VQC settings.
        self.mlp_width = int(kwargs.get("mlp_width", 10))
        self.mlp_layers = int(kwargs.get("mlp_layers", self.n_layers))
        self.mlp_concept_layer = int(kwargs.get("mlp_concept_layer", self.concept_layer))
        self.train_valid_split_ratio = [5 / 6, 1 / 6]
        self.kernel = 4
        self.base_code = [self.n_layers, 2, 3, 4, 1]
           
