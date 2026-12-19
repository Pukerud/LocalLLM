"""Fixed entrypoint for the retained Nano95 Hive bundle."""
from localllm.hive.llama_supervisor import main
from localllm.models.nano95 import profile

if __name__ == '__main__':
    main(profile)
