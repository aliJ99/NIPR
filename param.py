from Transformations import AddNoise


nc=3 #number of channels
test_size=50
batch_size_test = 50 #Test batch size 
image_size = 256 #Image size
test_loader_workers = 1

method="PGD" #PGD or GMRED 


Inverse_problem="Inpainting" # "SUPRES" Or "Inpainting"or GBlur
factor = 2 #Super resolultion subsampling factor
ratio=0.6
blur=0.7
sgma=3



mu=1 #First step size that will be adjusted through the PGD iteration.
seuil=1e-6 #Threshold to stop PGD
k_max=200 #Maximum iteration of PGD
ite_greed=5



sigma=0.0 #Noise level
gaussian_noise = AddNoise(std_range=[sigma, sigma]) #Noise operation to be added on the image
erreur=0.01   #Error criterion related to the selection of the PGD convergence iteration. 
Working_directory="stable_recovery_CelebA/DRUNET_CelebA/" #Working directory
Modeles_file=Working_directory+"Modele_CelebA/"   #Location of AE models.
Result_file=Working_directory+"Results/"#Location of rESULT folder.
 
saveimg=False
Print=True

