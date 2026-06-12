"""
Project Serpico — Sentinel V2: Loss Functions
==============================================
Dengesiz sınıf problemleri için özelleştirilmiş kayıp fonksiyonları.

Neden Focal Loss?
    Fraud detection verisinde sınıf dağılımı aşırı dengesizdir
    (genellikle %97+ normal, %1-3 fraud). Standart CrossEntropyLoss
    bu durumda:
    - Kolay negatif örneklere (normal işlemler) odaklanır
    - Zor pozitif örnekleri (fraud) yeterince öğrenemez
    - Sınıf ağırlığı (weights) bile tam çözüm olmaz

    Focal Loss (Lin et al., 2017):
    - Kolay örneklerin gradient katkısını azaltır
    - Zor örneklere otomatik odaklanır
    - γ (gamma) parametresi ile odaklanma derecesi ayarlanır

    FL(p_t) = -α_t · (1 - p_t)^γ · log(p_t)

    γ=0 → standart CE'ye eşdeğer
    γ=2 → kolay örneklerin katkısı ~%90 azalır (önerilen değer)
"""

import torch
import torch.nn.functional as F


class FocalLoss(torch.nn.Module):
    """
    Focal Loss — dengesiz sınıflar için adaptif kayıp fonksiyonu.

    Parameters
    ----------
    alpha : Tensor [num_classes], optional
        Her sınıf için ağırlık faktörü.
        Örn: [1.0, 50.0] → fraud sınıfına 50x ağırlık.
        None ise tüm sınıflar eşit ağırlıkta.
    gamma : float
        Odaklanma parametresi (focusing parameter).
        - γ = 0 → Standart Cross Entropy (odaklanma yok)
        - γ = 1 → Orta düzey odaklanma
        - γ = 2 → Güçlü odaklanma (önerilen)
        - γ = 5 → Çok agresif (aşırı zor örneklere odaklanır)
    reduction : str
        'mean' | 'sum' | 'none'
    """

    def __init__(
        self,
        alpha: torch.Tensor = None,
        gamma: float = 2.0,
        label_smoothing: float = 0.0,
        reduction: str = 'mean',
    ):
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.reduction = reduction

        # register_buffer: model.to(device) ile otomatik taşınır,
        # ama optimizer parametrelerine dahil edilmez.
        if alpha is not None:
            self.register_buffer('alpha', alpha)
        else:
            self.alpha = None

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        inputs : Tensor [N, C]
            Model çıktısı (logitler, softmax ÖNCESİ)
        targets : Tensor [N]
            Gerçek sınıf indeksleri (0 veya 1)

        Returns
        -------
        Tensor
            Focal loss değeri
        """
        # 1. Standart Cross Entropy (ağırlıksız, element-wise)
        #    Label smoothing: fraud=1.0 → 0.95 — aşırı güvenmeyi önler
        ce_loss = F.cross_entropy(
            inputs, targets, reduction='none',
            label_smoothing=self.label_smoothing,
        )

        # 2. Doğru sınıfın olasılığı: p_t = exp(-CE)
        pt = torch.exp(-ce_loss)

        # 3. Focal modülasyon: (1 - p_t)^γ
        #    Kolay örneklerde p_t ≈ 1 → ağırlık ≈ 0 (katkısı yok)
        #    Zor örneklerde p_t ≈ 0 → ağırlık ≈ 1 (tam katkı)
        focal_weight = (1.0 - pt) ** self.gamma

        # 4. Sınıf ağırlığı (alpha) uygula
        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_weight * ce_loss
        else:
            focal_loss = focal_weight * ce_loss

        # 5. Reduction
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss

    def __repr__(self):
        alpha_str = f"[{', '.join(f'{a:.1f}' for a in self.alpha)}]" if self.alpha is not None else "None"
        return f"FocalLoss(gamma={self.gamma}, alpha={alpha_str})"
