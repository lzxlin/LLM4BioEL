import numpy as np
import torch
from numpy import typing as npt
from transformers import LogitsProcessor


class RestrictiveTokensLogitsProcessor(LogitsProcessor):
    """ Restrictive decoding is done by adding logits_bias to the relevant tokens. Based on:
    https://help.openai.com/en/articles/5247780-using-logit-bias-to-define-token-probability
    """

    def __init__(self,
                 restrictive_token_ids: npt.NDArray[int],
                 eos_token_id: int,
                 prompt_length_to_skip: int = 0,
                 logits_bias: int = 100):
        self.restrictive_token_ids = restrictive_token_ids
        self.eos_token_id = eos_token_id
        self.logits_bias = logits_bias
        self.prompt_length_to_skip = prompt_length_to_skip
        self.mask = np.ones(restrictive_token_ids.shape[0], dtype=bool)

        self._preprocess_restrictive_array()

    def _preprocess_restrictive_array(self):
        # extend restrictive_token_ids to include eos as last token for each sequence
        if not (self.restrictive_token_ids[:, -1] == self.eos_token_id).all():
            self.restrictive_token_ids = np.column_stack(
                (self.restrictive_token_ids, np.ones(self.restrictive_token_ids.shape[0]) * self.eos_token_id)). \
                astype(int)

    def update_new_prompt_length_to_skip(self, prompt_length_to_skip: int):
        self.prompt_length_to_skip = prompt_length_to_skip
        self.mask = np.ones(self.restrictive_token_ids.shape[0], dtype=bool)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        assert input_ids.shape[0] == 1, "This implementation doesn't support batching"
        new_tokens_length = input_ids.shape[-1] - self.prompt_length_to_skip
        if new_tokens_length > 0:
            self.mask = self.mask & (self.restrictive_token_ids[:, new_tokens_length - 1] == input_ids[
                0, -1].item())
        scores[:, self.restrictive_token_ids[self.mask, new_tokens_length]] += self.logits_bias
        return scores


class DynamicRestrictiveTokensLogitsProcessor(LogitsProcessor):
    """ Restrictive decoding is done by adding logits_bias to the relevant tokens. Based on:
    https://help.openai.com/en/articles/5247780-using-logit-bias-to-define-token-probability
    """

    def __init__(self,
                 restrictive_token_ids: npt.NDArray[int],
                 eos_token_id: int,
                 logits_bias_map: dict,
                 logits_bias_base: float,
                 prompt_length_to_skip: int = 0):
        self.restrictive_token_ids = restrictive_token_ids
        self.eos_token_id = eos_token_id
        self.logits_bias_map = logits_bias_map
        self.logits_bias_base = logits_bias_base
        self.prompt_length_to_skip = prompt_length_to_skip
        self.mask = np.ones(restrictive_token_ids.shape[0], dtype=bool)
        self._preprocess_restrictive_array()

    def _preprocess_restrictive_array(self):
        # extend restrictive_token_ids to include eos as last token for each sequence
        if not (self.restrictive_token_ids[:, -1] == self.eos_token_id).all():
            self.restrictive_token_ids = np.column_stack((
                self.restrictive_token_ids,
                np.ones(self.restrictive_token_ids.shape[0]) * self.eos_token_id
            )).astype(int)

    def update_new_prompt_length_to_skip(self, prompt_length_to_skip: int):
        self.prompt_length_to_skip = prompt_length_to_skip
        self.mask = np.ones(self.restrictive_token_ids.shape[0], dtype=bool)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor):
        assert input_ids.shape[0] == 1, "This implementation doesn't support batching"
        new_tokens_length = input_ids.shape[-1] - self.prompt_length_to_skip
        if new_tokens_length > 0:
            self.mask = self.mask & (
                self.restrictive_token_ids[:, new_tokens_length-1] == input_ids[0, -1].item()
            )
        if self.logits_bias_map.__contains__(new_tokens_length):
            logits_bias = torch.tensor([[
                self.logits_bias_map[new_tokens_length].get(token_id, 0.0)
                for token_id in self.restrictive_token_ids[self.mask, new_tokens_length]
            ]], device='cuda:0')
        else:
            logits_bias = self.logits_bias_base
        scores[:, self.restrictive_token_ids[self.mask, new_tokens_length]] += logits_bias
        return scores


class DynamicDistributionRestrictiveTokensLogitsProcessor(LogitsProcessor):
    """
    Restrictive decoding is done by balancing the distribution of given scores and original logits distribution.
    Contrastive decoding is done by computing the entropy of the distribution of the given scores and original logits and computing the weighted sum for the two distributions.
    """

    def __init__(self,
                 restrictive_token_ids: npt.NDArray[int],
                 eos_token_id: int,
                 logits_bias_map: dict,
                 logits_bias_base: float,
                 prompt_length_to_skip: int = 0,
                 skip_contrast: int = 0,
                 fixed_alpha: float = -1.0):
        self.restrictive_token_ids = restrictive_token_ids
        self.eos_token_id = eos_token_id
        self.logits_bias_map = logits_bias_map
        self.logits_bias_base = logits_bias_base
        self.prompt_length_to_skip = prompt_length_to_skip
        self.fixed_alpha = fixed_alpha
        self.skip_contrast = skip_contrast
        self.mask = np.ones(restrictive_token_ids.shape[0], dtype=bool)
        self._preprocess_restrictive_array()

    def _preprocess_restrictive_array(self):
        # extend restrictive_token_ids to include eos as last token for each sequence
        if not (self.restrictive_token_ids[:, -1] == self.eos_token_id).all():
            self.restrictive_token_ids = np.column_stack((
                self.restrictive_token_ids,
                np.ones(self.restrictive_token_ids.shape[0]) * self.eos_token_id
            )).astype(int)

    def update_new_prompt_length_to_skip(self, prompt_length_to_skip: int):
        self.prompt_length_to_skip = prompt_length_to_skip
        self.mask = np.ones(self.restrictive_token_ids.shape[0], dtype=bool)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor):
        assert input_ids.shape[0] == 1, "This implementation doesn't support batching"
        new_tokens_length = input_ids.shape[-1] - self.prompt_length_to_skip
        if new_tokens_length > 0 and new_tokens_length <= self.restrictive_token_ids.shape[1]:
            self.mask = self.mask & (
                self.restrictive_token_ids[:, new_tokens_length-1] == input_ids[0, -1].item()
            )
        # if logits_bias_map contains the new_tokens_length, take the bias distribution
        if self.logits_bias_map.__contains__(new_tokens_length):
            # Contrastive decoding
            if self.skip_contrast == 0:
                distr_bias = torch.tensor([[
                    self.logits_bias_map[new_tokens_length].get(token_id, 0.0)
                    for token_id in self.restrictive_token_ids[self.mask, new_tokens_length]
                ]], device='cuda:0')
                distr_origin = scores[:, self.restrictive_token_ids[self.mask, new_tokens_length]]
                # normalize the distribution
                distr_bias_norm = distr_bias / torch.sum(distr_bias, dim=-1, keepdim=True)
                distr_origin_norm = distr_origin / torch.sum(distr_origin, dim=-1, keepdim=True)
                # compute entropy
                entropy_bias = -torch.sum(distr_bias_norm * torch.log(distr_bias_norm + 1e-10), dim=-1)
                entropy_origin = -torch.sum(distr_origin_norm * torch.log(distr_origin_norm + 1e-10), dim=-1)
                # contrastive decoding by contrastive entropy
                w_bias = 1 / (entropy_bias + 1e-5)
                w_origin = 1 / (entropy_origin + 1e-5)
                alpha_bias = w_origin / (w_bias + w_origin)
                alpha_origin = w_bias / (w_bias + w_origin)
                if self.fixed_alpha > 0:
                    alpha_bias = self.fixed_alpha
                    alpha_origin = 1 - self.fixed_alpha
                scores[:, self.restrictive_token_ids[self.mask, new_tokens_length]] = (
                    alpha_origin * distr_origin + alpha_bias * distr_bias
                ).float()
            # Restrictive decoding
            # zero out the scores for the tokens that are not in the restrictive_token_ids
            zero_mask = torch.ones_like(scores, dtype=torch.bool)
            zero_mask[:, self.restrictive_token_ids[self.mask, new_tokens_length]] = False
            scores[zero_mask] = 0
        else:
            logits_bias = self.logits_bias_base
            scores[:, self.restrictive_token_ids[self.mask, new_tokens_length]] += logits_bias
        return scores
