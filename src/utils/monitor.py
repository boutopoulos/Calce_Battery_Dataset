class GradientMonitor:
    def __init__(self, model):
        self.model = model
        self.hooks = []
        self.grads = {}
        self._register_hooks()
        
    def _register_hooks(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:

                def hook_fn(grad, name=name):
                    if grad is not None:
                        self.grads[name] = grad.abs().mean().item()

                h = param.register_hook(hook_fn)
                self.hooks.append(h)

    def get_gradients(self):
        return self.grads

    def remove_hooks(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []

        
