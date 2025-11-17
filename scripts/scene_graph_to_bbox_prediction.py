import json
import os
import torch
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from sg2im.model import Sg2ImModel

def scene_graph_to_bbox_prediction(scene_graphs_json,device = "cpu",checkpoint = "sg2im-models/vg128.pt"):

  if device == 'cpu':
    device = torch.device('cpu')
  elif device == 'gpu':
    device = torch.device('cuda:0')
    if not torch.cuda.is_available():
      device = torch.device('cpu')

  map_location = 'cpu' if device == torch.device('cpu') else None
  checkpoint = torch.load(checkpoint, map_location=map_location)
  model = Sg2ImModel(**checkpoint['model_kwargs'])
  model.load_state_dict(checkpoint['model_state'])
  model.eval()
  model.to(device)

  with torch.no_grad():
    bbox = model.forward_json(scene_graphs_json)
    return bbox.numpy()
  


