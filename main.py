from import_large_model import import_large_model 
import torch
import tensorflow as tf

from training_loop import train
from testing_loop import test
from model import model
from torchvision import transforms

# The FSDP imports
import os
import torch.distributed as dist


from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed import init_process_group
from torch.distributed.fsdp.wrap import wrap

# setting up for one process per GPU (i.e pytorch distributed run)
def setup_distributed():
    # Initialise distributed communication group using NCCL backend to exchange tensor parameters
    dist.init_process_group(backend="nccl")
    # tells cuda which GPU to use
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))


# calling the funciton to initialise for PyTorch’s distributed process group for multi-process multi-GPU training
setup_distributed()
# picks the GPU device that this particular process should use
device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))


# device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

# Custom Dataset class to handle transformations


cifar = tf.keras.datasets.cifar10    
(x_train_full, y_train_full), (x_test, y_test) = cifar.load_data()
# Do not normalize here; ToTensor() will handle it.
x_valid, x_train = x_train_full[:5000], x_train_full[5000:]
y_valid, y_train = y_train_full[:5000], y_train_full[5000:]

preprocess = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.4914, 0.4822, 0.4465),
                         std=(0.2470, 0.2435, 0.2616)),
])

big_model = import_large_model()
# wrapping large model to FSDP
big_model = big_model.to(device)

big_model = FSDP(big_model)
small_model = model(in_channels=3,pixel_size=32,num_classes=10).to(device)
train(big_model,small_model,x_train,y_train,x_valid,y_valid, preprocess=preprocess)
test(big_model,small_model,x_test,y_test)

# Clean up distributed processes
dist.destroy_process_group()