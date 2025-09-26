import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    def __init__(self,dim,eps):
        super(RMSNorm, self).__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        # x.pow(2).mean(-1, keepdim=True)计算了输⼊x的平⽅的均值
        # torch.rsqrt是平⽅根的倒数，这样就得到了RMSNorm的分⺟部分，再加上eps防⽌分⺟为0
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True)+self.eps)

    def forward(self, x):
        output = self._norm(x.float()).type_as(x)
        return output * self.weight
