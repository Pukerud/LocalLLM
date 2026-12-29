"""Fixed entrypoint for the Hy4.1-Flash GSQ-RCO + GCSA Hive bundle."""
from localllm.hive.llama_supervisor import main
from localllm.models.hy41 import profile

if __name__ == '__main__':
    main(profile)
