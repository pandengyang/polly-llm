class GPTDatasetV1():
  def __init__(self, txt, max_length,strider):
    self.input_ids = []
    self.target_ids = []

    token_ids = list(txt)
    for i in range(0, len(token_ids) - max_length, strider):
      input_chunk = token_ids[i:i + max_length]
      target_chunk = token_ids[i + 1:i + max_length + 1]

      self.input_ids.append(input_chunk)
      self.target_ids.append(target_chunk)

  def __str__(self):
    samples = []
    for i in range(len(self.input_ids)):
      samples.append(f"{self.input_ids[i]} -> {self.target_ids[i]}")
      
    return "\n".join(samples)