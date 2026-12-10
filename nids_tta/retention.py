"""KAN-specific EWC retention."""

import torch

from .losses import labels_of, make_criterion


class KAN_Retention:
    """
    KAN-specific Elastic Weight Consolidation (EWC).

    run_ctta applies the penalty (via ewc, ewc_lambda) when EWC_LAMBDA > 0.
    """
    def __init__(self, model, dataloader, device, params_to_protect):
        self.model = model
        self.dataloader = dataloader
        self.device = device
        self.params_to_protect = params_to_protect

        self.optpar_dict = {id(p): p.data.clone().detach()
                            for p in self.params_to_protect}

        print('[KAN Retention] Computing Fisher Information on Source Data...')
        self.fisher_dict = self._compute_fisher()
        print('[KAN Retention] Initialization Complete.')

    def _compute_fisher(self):
        fisher_dict = {id(p): torch.zeros_like(p.data) for p in self.params_to_protect}
        prev_flags = {id(p): p.requires_grad for p in self.params_to_protect}
        for p in self.params_to_protect:
            p.requires_grad_(True)

        was_training = self.model.training
        self.model.eval()
        # Compute Fisher under the same imbalance-aware criterion used in
        # training, so parameter importance reflects the actual loss landscape.
        ce_crit = make_criterion(labels_of(self.dataloader), self.device)

        num_samples = 0
        for x, y in self.dataloader:
            x, y = x.to(self.device), y.to(self.device)
            self.model.zero_grad()
            logits, _, _ = self.model(x)
            loss = ce_crit(logits, y)
            loss.backward()
            for p in self.params_to_protect:
                if p.grad is not None:
                    fisher_dict[id(p)] += (p.grad.data ** 2) * x.size(0)
            num_samples += x.size(0)

        for p in self.params_to_protect:
            fisher_dict[id(p)] /= max(num_samples, 1)
            p.requires_grad_(prev_flags[id(p)])
        self.model.zero_grad(set_to_none=True)
        if was_training:
            self.model.train()
        return fisher_dict

    def penalty(self):
        """EWC penalty: sum( Fisher * (theta - theta_source)^2 )."""
        loss = torch.tensor(0.0, device=self.device)
        for p in self.params_to_protect:
            fisher = self.fisher_dict[id(p)]
            optpar = self.optpar_dict[id(p)]
            loss = loss + (fisher * (p - optpar) ** 2).sum()
        return loss
