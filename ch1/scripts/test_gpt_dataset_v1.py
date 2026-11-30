from polly_llm_ch1.gpt_dataset_v1 import GPTDatasetV1


text = "彻底的唯物主义者是无所畏惧的。"
dataset = GPTDatasetV1(txt=text, max_length=5, strider=1)

print(dataset)
