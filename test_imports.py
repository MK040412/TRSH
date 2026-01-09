import sys
sys.path.insert(0, '/workspace/VLA_Evaluation/RDT2')
sys.path.insert(0, '/workspace/VLA_Evaluation/src/evaluation')

try:
    from vqvae import MultiVQVAE
    print("vqvae import OK")
except Exception as e:
    print(f"vqvae import FAILED: {e}")

try:
    from models.normalizer import LinearNormalizer
    print("normalizer import OK")
except Exception as e:
    print(f"normalizer import FAILED: {e}")

try:
    from utils import batch_predict_action
    print("utils import OK")
except Exception as e:
    print(f"utils import FAILED: {e}")

print("All imports test complete!")
