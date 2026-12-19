"""Fixed entrypoint for the Muse Glimmer 1.5 Hive bundle."""
from localllm.hive.llama_supervisor import main
from localllm.models.glimmer import profile

if __name__ == '__main__':
    main(profile)
