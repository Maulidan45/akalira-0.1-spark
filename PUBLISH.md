# Publish Akalira Spark 8B on two platforms

The release root is suitable for local testing. Before any publication, verify repo owner, branch, access and visibility. Use an Akalira organization repo, and keep the small Base Model & License section in the README. The trained adapter requires its pinned upstream base; do not claim the ZIP contains full standalone weights.

## GitHub source repository
Use README.md, LICENSE, NOTICE, DEPLOY.md, PUBLISH.md, model-info.json, runtime-source.json, requirements.txt, .gitignore, the Python source files, and sanitized benchmark summaries. The prepared synthetic train/eval data may be included after checking redistribution terms and sensitive content. For an initial release the scripts and metadata can be published without publishing datasets. Do not push .env files, API keys, raw logs, optimizer state, cache, base weights, or checkpoint ZIP files.

## Hugging Face model repository
At the root use README.md (model card + YAML), LICENSE, NOTICE, adapter_config.json, adapter_model.safetensors, tokenizer config/files, model-info.json, DEPLOY.md, runtime_profiles.py, spark_chat.py, serve_spark.py, fetch_weights.py, requirements.txt. Add optimized/spark-adapter.gguf, functional-tests.json and sanitized benchmark results. Retain the exact model provenance. Users can choose either verified Q3_K_M or Q4_K_M base from the pinned URLs. Do not upload unrelated original base weights under Akalira's name.

## Visibility and authentication
Stage privately first and review file contents. Publish only when the owner confirms. Keep personal tokens out of chat and code. GitHub auth must grant write to the exact repo. HF model repo upload can use authenticated CLI or the official upload UI. A repository upload is not a running inference API.
