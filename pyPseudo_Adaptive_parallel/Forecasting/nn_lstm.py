import torch
import torch.nn as nn

#from main_code import device

class ModelLSTM(nn.Module):

    def __init__(self, num_modes, act_fn, hidden_size, num_layers=1, p = 3, device = torch.device("cuda")): 

        super().__init__()

        self.num_modes      = num_modes 
        self.hidden_size    = hidden_size 
        self.num_layers     = num_layers 
        self.device         = device 

        self.lstm = nn.LSTM(
            input_size    = self.num_modes, 
            hidden_size   = hidden_size, 
            num_layers    = num_layers,
            batch_first   = True).to(self.device)

        self.dense_block = nn.Sequential(
            
            nn.Linear(
                in_features   = hidden_size, 
                out_features  = 200).to(self.device),

            act_fn,

            nn.Linear(
                in_features   = 200, 
                out_features  = 200).to(self.device),

            act_fn
        )

        self.last_dense = nn.Linear(
                in_features   = 200, 
                out_features  = p * self.num_modes).to(self.device)

        self.initialize_weights()

        return

    def initialize_weights(self):

        for name, param in self.named_parameters():

            if name.startswith("lstm"):

                if 'weight_ih' in name:
                    
                    nn.init.xavier_uniform_(param.data)

                elif 'weight_hh' in name:

                    nn.init.orthogonal_(param.data)

                elif 'bias_ih' in name:

                    torch.nn.init.zeros_(param.data)

                    n = param.size(0)
                    param.data[(n // 4):(n // 2)].fill_(1)

                elif 'bias_hh' in name:

                    torch.nn.init.zeros_(param.data)

            elif name.startswith("dense"):

                if name.endswith("weight"):

                    nn.init.kaiming_uniform_(param.data, nonlinearity = 'relu')

                else:

                    torch.nn.init.zeros_(param.data)

            else:

                if name.endswith("weight"):

                    nn.init.xavier_uniform_(param.data)

                else:

                    torch.nn.init.zeros_(param.data)

        return

    def forward(self, x_in, h = None, c = None):

        if h is None or c is None:
            h = torch.zeros(self.num_layers, x_in.size(0), self.hidden_size, device=self.device)
            c = torch.zeros(self.num_layers, x_in.size(0), self.hidden_size, device=self.device)

        out, (hn, cn) = self.lstm(x_in, (h, c))
        x = out[:, -1, :]

        x = self.dense_block(x)

        x_out = self.last_dense(x)[:, None, :]

        return x_out, (hn, cn) 