import torch

class Mask:
    def __init__(self, strategy):
        self.strategy = strategy

    def network_groups(self):
        return [
            ["src_prefix", "meta.cric.src.name", "meta.cric.src.asn", "src_port_log"],
            ["dst_prefix", "meta.cric.dst.name", "meta.cric.dst.asn", "dst_port_log"],
        ]

    def required_fields(self):
        if self.strategy == "random":
            return []
        if self.strategy == "activity":
            return ["meta.activity_id"]
        if self.strategy == "application":
            return ["meta.application"]
        if self.strategy == "activity-application":
            return ["meta.activity_id", "meta.application"]
        if self.strategy == "full-network":
            source_fields, destination_fields = self.network_groups()
            return source_fields + destination_fields
        if self.strategy == "half-network":
            return []
        raise ValueError(f"Unknown mask strategy: {self.strategy}")

    def sample(self, batch_size, preprocessor, num_context, num_target, device):
        field_names = preprocessor.category_columns + preprocessor.numeric_columns
        num_tokens = len(field_names)
        required_indices = [field_names.index(name) for name in self.required_fields()]
        group_indices = []
        if self.strategy == "half-network":
            for group in self.network_groups():
                group_indices.append([field_names.index(name) for name in group])

        required_count = len(group_indices[0]) if group_indices else len(required_indices)
        if num_context < 1 or num_target < required_count:
            raise ValueError("Mask counts are too small for this strategy")
        if num_target < 1 or num_context + num_target > num_tokens:
            raise ValueError("Mask counts do not fit the available fields")

        context_masks = torch.empty((batch_size, num_context), dtype=torch.long, device=device)
        target_masks = torch.empty((batch_size, num_target), dtype=torch.long, device=device)
        group_choices = None
        if group_indices:
            group_choices = torch.randint(0, len(group_indices), (batch_size,), device=device).tolist()

        for row in range(batch_size):
            random_order = torch.randperm(num_tokens, device=device).tolist()
            target_indices = required_indices.copy()
            if group_choices is not None:
                target_indices = group_indices[group_choices[row]].copy()

            for index in random_order:
                if index not in target_indices and len(target_indices) < num_target:
                    target_indices.append(index)

            context_indices = []
            for index in random_order:
                if index not in target_indices and len(context_indices) < num_context:
                    context_indices.append(index)

            target_masks[row] = torch.tensor(sorted(target_indices), device=device)
            context_masks[row] = torch.tensor(sorted(context_indices), device=device)

        return context_masks, target_masks
