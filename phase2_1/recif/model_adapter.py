import json, torch
from common import UP, DEVICE
from modeling.models import TigerModel
from transformers.modeling_outputs import BaseModelOutput


def make_model():
    m = json.loads((UP / "configs/tiger_train_config.json").read_text())["model"]
    m.pop("top_k")
    m.update(codebook_size=8192, sem_id_len=3, num_beams=32, num_return_sequences=32)
    return Adapter(**m).to(DEVICE)


class Adapter(TigerModel):
    def supervised(self, x, y):
        return self.model(
            input_ids=x, attention_mask=x.ne(self.config.pad_token_id), labels=y
        )

    def generate32(self, x, trie):
        return self.model.generate(
            input_ids=x,
            attention_mask=x.ne(self.config.pad_token_id),
            max_new_tokens=3,
            num_beams=32,
            num_return_sequences=32,
            do_sample=False,
            logits_processor=[trie],
        )[:, 1:].reshape(len(x), 32, 3)

    def score(self, x, y):
        mask = x.ne(self.config.pad_token_id)
        hidden = self.model.encoder(input_ids=x, attention_mask=mask).last_hidden_state
        n = y.shape[1]
        labels = y.flatten(0, 1)
        logits = self.model(
            encoder_outputs=BaseModelOutput(
                last_hidden_state=hidden.repeat_interleave(n, 0)
            ),
            attention_mask=mask.repeat_interleave(n, 0),
            decoder_input_ids=self.model._shift_right(labels),
        ).logits
        return (
            logits.float()
            .log_softmax(-1)
            .gather(-1, labels[..., None])
            .sum(1)
            .reshape(len(x), n)
        )
