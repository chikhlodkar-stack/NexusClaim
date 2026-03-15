import torch
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv

class FraudGNN(torch.nn.Module):
    def __init__(self):
        super(FraudGNN, self).__init__()
        self.conv1 = GCNConv(3, 16) # 3 node features (e.g., claim frequency, dollar amount, location)
        self.conv2 = GCNConv(16, 2) # 2 output classes: Legit, Fraud

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = self.conv1(x, edge_index).relu()
        x = self.conv2(x, edge_index)
        return x

class FraudDetector:
    def __init__(self):
        self.model = FraudGNN()
        
    def check_fraud(self, node_features, edge_index):
        # In production, this pulls from a Neo4j Graph Database
        data = Data(x=torch.tensor(node_features, dtype=torch.float), 
                    edge_index=torch.tensor(edge_index, dtype=torch.long))
        
        output = self.model(data)
        prediction = output.argmax(dim=1).item()
        return "Fraud Risk High" if prediction == 1 else "Legitimate"