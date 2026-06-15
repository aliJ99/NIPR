"""
    This python script should encompass all the different parameter and hyperparameters of our training/evaluation
    of our model.
"""
# PATH TO DATA AND TRAINING ID
result_folder = "../saved_models/"

batch_size_train = 64
batch_size_test = 64

train_data_size = 10000  #10000
eval_data_size = 2500  #2500

# learning_rate = 0.0000025
learning_rate = 0.00005
train_loader_shuffle = True
val_loader_shuffle = True

image_size = 256

# number of workers (i.e process) that are able to be used by when loading the data
train_loader_workers = 1
val_loader_workers = 1

# the progress should be a value between 1 and 100
# It allows you to print data about the training every "interval%" (10% for example)
progress_interval = 5
nc=3



# Hyperparameters
batch_size = 64
learning_rate = 0.0001
epochs = 40# Increase the total number of epochs
subset_size = train_data_size  # Change this to the desired subset size
visualize_interval = 10  # Visualize results every 10 epochs    
fixed_point_ratio=0.01





lambda_srr = 0 #Regularization coefficient
lambda_sor=0.1 
cluster_path='./stable_recovery_CelebA/DRUNET_CelebA/'
