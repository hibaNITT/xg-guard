. Understand the two folders.

datasets_local/ is for training. It holds normal-only agent dialogue, which is all the unsupervised model needs. It includes two small files from GPT-4o-mini:
MA_CSQA_local_train_dataset.json
MA_CSQA_local_test_dataset.json

The paths are set in load_data/dataset_paths.py.

datasets_online/ is for evaluation. It holds the agent-graph and attacker setup (which agents exist, who is malicious, how they connect). The live LLM generates the dialogue during evaluation, which is why it costs API calls. The folders are:
MA/agent_graph_dataset/memory_attack/
MA-CSQA/agent_graph_dataset/memory_attack/
PI/agent_graph_dataset/{csqa,gsm8k,mmlu}/
TA/agent_graph_dataset/tool_attack/



# data format
python3 - <<'EOF'
import json
d = json.load(open("datasets_local/MA_CSQA_local_train_dataset.json"))
print(type(d), len(d))
x = d[0] if isinstance(d, list) else next(iter(d.items()))
print(json.dumps(x, indent=2)[:1500])
EOF


Step 3 is the graph-context model. It comes after embeddings because it needs both each agent’s vectors and the graph edges to mix information between communicating agents. I’ll check your current files and the PyG dependency before creating just model.py.


Step 4 will train only from datasets_local: for each training record, we’ll use its first-round agent messages and training adjacency matrix. The attacker indices stay unused during training; the local test split and datasets_online are not touched here. I’ll compare the official loss loop with the current data, embedding, and model interfaces, then build the training module in small, reviewable chunks.



# when will we start using the online dataste and use actuall llms and connect the apis ? 


