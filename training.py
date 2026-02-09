#import modules
import torch
import torch.nn as nn

from torch.optim import Adam
from torch.distributions.uniform import Uniform
from torch.utils.data import TensorDataset , DataLoader

import lightning as L

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns



Inputs = torch.tensor([
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0]
])

Labels = torch.tensor([
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
    [0.0, 1.0, 0.0, 0.0]
])



dataset = TensorDataset(Inputs , Labels)
dataloader = DataLoader(dataset)

# class WordEmbeddingFromScratch(L.LightningModule):
#     def __init__(self):
#         "Create and initialize Weight tensors , and create the loss function"


#         super().__init__()
#         MinVal = -0.5
#         MaxVal = 0.5

#         self.input1_w1 = nn.Parameter(Uniform(MinVal , MaxVal).sample())
#         self.input1_w2 = nn.Parameter(Uniform(MinVal , MaxVal).sample())
#         self.input2_w1 = nn.Parameter(Uniform(MinVal , MaxVal).sample())
#         self.input2_w2 = nn.Parameter(Uniform(MinVal , MaxVal).sample())
#         self.input3_w1 = nn.Parameter(Uniform(MinVal , MaxVal).sample())
#         self.input3_w2 = nn.Parameter(Uniform(MinVal , MaxVal).sample())
#         self.input4_w1 = nn.Parameter(Uniform(MinVal , MaxVal).sample())
#         self.input4_w2 = nn.Parameter(Uniform(MinVal , MaxVal).sample())

#         self.output1_w1 = nn.Parameter(Uniform(MinVal , MaxVal).sample())
#         self.output1_w2 = nn.Parameter(Uniform(MinVal , MaxVal).sample())
#         self.output2_w1 = nn.Parameter(Uniform(MinVal , MaxVal).sample())
#         self.output2_w2 = nn.Parameter(Uniform(MinVal , MaxVal).sample())
#         self.output3_w1 = nn.Parameter(Uniform(MinVal , MaxVal).sample())
#         self.output3_w2 = nn.Parameter(Uniform(MinVal , MaxVal).sample())
#         self.output4_w1 = nn.Parameter(Uniform(MinVal , MaxVal).sample())
#         self.output4_w2 = nn.Parameter(Uniform(MinVal , MaxVal).sample())

#         self.loss = nn.CrossEntropyLoss()

#     def forward(self, input):
#         "Make a forward pass through the network"
#         input = input[0]
#         input_to_top_hidden = ((input[0] * self.input1_w1) +
#                                 (input[1] * self.input2_w1) +
#                                 (input[2] * self.input3_w1) +
#                                 (input[3] * self.input4_w1))
#         input_to_bottom_hidden = ((input[0] * self.input1_w2) +
#                                 (input[1] * self.input2_w2) +
#                                 (input[2] * self.input3_w2) +
#                                 (input[3] * self.input4_w2))
    
#         output1 = ((input_to_top_hidden * self.output1_w1) + (input_to_bottom_hidden * self.output1_w2))
#         output2 = ((input_to_top_hidden * self.output2_w1) + (input_to_bottom_hidden * self.output2_w2))
#         output3 = ((input_to_top_hidden * self.output3_w1) + (input_to_bottom_hidden * self.output3_w2))
#         output4 = ((input_to_top_hidden * self.output4_w1) + (input_to_bottom_hidden * self.output4_w2))
    
#         output_presoftmax = torch.stack([output1 , output2 , output3 , output4])
#         return (output_presoftmax)

#     def configure_optimizers(self):
#         "Configure Adam Optimizer"
#         return Adam(self.parameters() , lr=0.1) #lr is 0.1



#     def training_step(self ,  batch , batch_idx):
#         "Calculate Loss"
#         input_i , label_i = batch
#         output_i = self.forward(input_i)
#         loss = self.loss(output_i , label_i[0])

#         return loss 
    

# modelFromSratch = WordEmbeddingFromScratch()

# # print("Before Optimization , the parameters are... ")
# # for name , param in modelFromSratch.named_parameters():
# #     print(name , param)


# data = {

#     "w1" : [modelFromSratch.input1_w1.item(),
#             modelFromSratch.input2_w1.item(),
#             modelFromSratch.input3_w1.item(),
#             modelFromSratch.input4_w1.item()],
#     "w2" : [modelFromSratch.input1_w2.item(),
#             modelFromSratch.input2_w2.item(),
#             modelFromSratch.input3_w2.item(),
#             modelFromSratch.input4_w2.item()],

#     "token" : ["Troll2" , "is" , "great" , "Gymkata"],
#     "input" : ["input1" , "input2" , "input3" , "input4"]

# }

# df = pd.DataFrame(data)
# print("DATA : ")
# print(df)

# sns.scatterplot(data=df , x = "w1" , y="w2")
# for i in range(4):
#     plt.text(df.w1[i] , df.w2[i] , df.token[i] , horizontalalignment='left' , size='medium'  , weight = 'semibold' , color='black')

# plt.show()


# trainer = L.Trainer(max_epochs=100)
# trainer.fit(modelFromSratch , train_dataloaders=dataloader)

# sns.scatterplot(data=df , x = "w1" , y="w2")
# for i in range(4):
#     plt.text(df.w1[i] , df.w2[i] , df.token[i] , horizontalalignment='right' , size='medium'  , weight = 'semibold' , color='black')

# plt.show()





class WordEmbeddingWithLinear(L.LightningModule):
    def __init__(self):
        super().__init__()
        self.input_to_hidden = nn.Linear(in_features=4 , out_features= 2 , bias=False)
        self.hidden_to_output = nn.Linear(in_features=2 , out_features=4 , bias=False)

        self.loss = nn.CrossEntropyLoss()

    def forward(self , input):
        hidden = self.input_to_hidden(input[0])
        output_values = self.hidden_to_output(hidden)
        return output_values
    def configure_optimizers(self):
        return Adam(self.parameters() , lr=0.1)
    def training_step(self ,  batch , batch_idx):
        "Calculate Loss"
        input_i , label_i = batch
        output_i = self.forward(input_i)
        loss = self.loss(output_i , label_i[0])

        return loss
    

modelLinear = WordEmbeddingWithLinear()

data = {

    "w1" : modelLinear.input_to_hidden.weight.detach()[0].numpy(),
    "w2" : modelLinear.input_to_hidden.weight.detach()[1].numpy(),

    "token" : ["Troll2" , "is" , "great" , "Gymkata"],
    "input" : ["input1" , "input2" , "input3" , "input4"]

}

df = pd.DataFrame(data)
print(df)

# sns.scatterplot(data=df , x = "w1" , y="w2")
# for i in range(4):
#     plt.text(df.w1[i] , df.w2[i] , df.token[i] , horizontalalignment='right' , size='medium'  , weight = 'semibold' , color='black')

# plt.show()

trainer = L.Trainer(max_epochs=100)
trainer.fit(modelLinear , train_dataloaders=dataloader)

# sns.scatterplot(data=df , x = "w1" , y="w2")
# for i in range(4):
#     plt.text(df.w1[i] , df.w2[i] , df.token[i] , horizontalalignment='right' , size='medium'  , weight = 'semibold' , color='black')

# plt.show()

print(modelLinear.input_to_hidden.weight)

softmax = nn.Softmax(dim = 0) # dim is 0 because it for rows if we do dim to 1 it is for coloumns
print(torch.round(softmax(modelLinear(torch.tensor([[0. , 1. , 0. , 0.]]))) , decimals=2))