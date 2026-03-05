class DualWeaverConfig:
    def __init__(
        self,
        adapter="WeaverMLP",
        input_channel=1,
        hf_model_type="timer",
        test_pred_len=96,
        test_n_sample=100,
        **kwargs
    ):
        """
        Configuration class for DualWeaver.
        
        Args:
            adapter (str): The FeatureWeaver type to use, either 'WeaverMLP' or 'WeaverCNN'.
            input_channel (int): Number of input channels for the time series data.
            hf_model_type (str): The underlying Hugging Face model type (e.g., 'timer', 'sundial').
            test_pred_len (int): Length of the prediction sequence.
            test_n_sample (int): Number of samples generated for testing (useful for probabilistic models like sundial).
            **kwargs: Additional configuration args.
        """
        self.adapter = adapter
        self.input_channel = input_channel
        self.hf_model_type = hf_model_type
        self.test_pred_len = test_pred_len
        self.test_n_sample = test_n_sample

        for key, value in kwargs.items():
            setattr(self, key, value)

    def to_dict(self):
        """Serializes this instance to a Python dictionary."""
        output = {"adapter": self.adapter, "input_channel": self.input_channel, "hf_model_type": self.hf_model_type, "test_pred_len": self.test_pred_len, "test_n_sample": self.test_n_sample}
        for key, value in self.__dict__.items():
            if key not in output:
                output[key] = value
        return output
