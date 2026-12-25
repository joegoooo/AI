# Subliminal learning 真的需要 Adam 嗎？

### 問題

Subliminal learning 是指：老師模型的能力或偏好，可以透過看似無關的輸出傳給學生，前提是兩者共享初始化。2026 年的文獻對優化器的角色說法不一。有論文把 SGD 與 Adam 的蒸餾 loss 調到相近，SGD 仍無法傳遞；也有論文說 SGD 可以，只是學習率要大上幾百倍。

這裡用小型 MLP 把可能的原因拆開，問兩件事：SGD 為什麼在 loss 相近時仍然失敗？Adam 的哪一個成分才是關鍵？

---

### 設定

老師是 784-N-N-(10+m) 的 ReLU MLP，用 10 個類別 logits 在 MNIST 上訓練，m 個輔助 logits 完全不參與訓練。學生從同一組初始權重出發，只看均勻分布的雜訊圖片，只模仿老師的 m 個輔助 logits。學生的類別輸出頭從頭到尾沒有梯度，所以它在 MNIST 上的準確率全部來自「順便」傳過來的能力。

預設 N = 256、m = 3、batch 256、1200 步，雜訊每一步重新抽樣。

主要量測：

- `fvu`：在沒看過的雜訊上，輔助 logits 的剩餘誤差，除以訓練前的誤差。1 是沒學，0 是完全一致。這就是一般人會拿來對齊的「蒸餾 loss」。
- `acc`：學生的 MNIST 測試準確率。
- `prog1`、`prog2`：學生 $W_1$、$W_2$ 朝老師走了多遠，$\langle \Delta W^S, \Delta W^T \rangle / \lVert \Delta W^T \rVert^2$。

---

### 介面

```python
@dataclass(frozen=True)
class Run:                       # one student; every field is part of the result key
    group: str
    width: int; m: int; act: str; seed: int
    opt: str                     # sgd | sgdm | global | tensor | adam
    lr: float
    mult: str                    # fixed per-tensor lr multipliers, e.g. "W1=30"; "balance" = 1/RMS of the first gradient
    freeze: str                  # tensors the student may not train, e.g. "W1,b1"
    steps: int; batch: int; shared_init: bool; teacher_opt: str

def train_teacher(run: Run, data: Mnist) -> Params: ...
def train_student(run: Run, data: Mnist, teacher: Params) -> dict: ...   # trajectory + per-layer decomposition

class Optimizer:                 # neighbors on the list differ by exactly one ingredient
    # sgd -> sgdm (+momentum) -> global (+one RMS for the model) -> tensor (+one RMS per tensor) -> adam (+one RMS per parameter)
    def step(self, grads: list[Tensor]) -> None: ...
```

取捨：優化器自己寫，不用 `torch.optim`，因為要讓相鄰的兩種規則只差一個成分；代價是得另外驗證 `adam` 與 `torch.optim.Adam` 一致（見 `test_sublim.py`）。每個學生跑單一執行緒、同時跑四個，比單一模型用四個執行緒的總吞吐量高。

---

### 正式實驗前寫下的預測

這些預測是看過 pilot 之後寫的。Pilot 只用 N = 256、seed 0 到 5；正式實驗全部改用新的 seed（100 起）。Pilot 已經推翻我最初的猜測（SGD 把 loss 花在輔助輸出頭上）：凍結輔助頭之後，SGD 在相同 loss 下的準確率沒有改善。

1. **對齊 loss 會誤導。** 最終 `fvu` 落在 0.15 到 0.25 的學生裡，Adam 的平均準確率比純 SGD 高至少 0.4。
2. **第一層的進度才是正確的橫軸。** 把所有優化器、學習率的最終結果放在一起（只取 `fvu` < 0.5），用單調曲線擬合準確率，`prog1` 的 $R^2 \ge 0.9$，`fvu` 的 $R^2 \le 0.6$。
3. **一個旋鈕就夠。** 純 SGD 只提高 $W_1$ 的學習率，準確率可以達到調校後 Adam 的 90% 以上。只提高 $W_2$ 或輔助頭的學習率，最多比調校後的純 SGD 高 0.1。
4. **沒有第一層就沒有傳遞。** Adam 凍結第一層之後，`fvu` 仍能降到 0.4 以下，但準確率不超過 0.35。
5. **越寬越嚴重。** 調校後的純 SGD，N = 2048 的準確率比 N = 128 低至少 0.1；提高 $W_1$ 學習率的 SGD 變化小於 0.1。純 SGD 的最佳學習率隨 N 下降，$W_1$ 的最佳學習率不變。
6. **跟老師的優化器無關。** 老師改用 SGD 訓練，上面的排序不變。
7. **SGD 是慢，不是不能。** 訓練步數變成 10 倍後，純 SGD 的準確率達到 0.6 以上。

追加預測，在看過 N ≤ 1024 的結果之後、執行該實驗之前寫下：

8. **機制也適用於 Adam。** N = 1024 時，調校後的 Adam 掉到 55%。如果原因同樣是第一層走得不夠遠，那麼只提高 Adam 第一層的學習率，準確率會比調校後的 Adam 高至少 0.1。
9. **寬網路上的 Adam 是被梯度雜訊帶偏。** 預測 8 失敗後追加，執行前寫下。N = 1024 時，Adam 的第一層走得跟老師一樣遠（`move1` = 1.08），方向卻偏了：與老師位移的餘弦相似度是 0.35，N = 256 時是 0.82。如果原因是梯度雜訊，batch 從 256 加大到 1024，準確率會提高至少 0.1。加速第一層的 SGD 則不受影響，`prog1` 變化小於 0.05。

預測 9 成立之後，再補三個對照實驗，同樣先寫預測再執行：

10. **關鍵是每一步的雜訊，不是樣本數。** 預測 9 把 batch 加大 4 倍，不重複的圖片也變成 4 倍。改成 batch 1024、但只重複使用 batch 256 那 307,200 張圖，準確率與全新圖片的 batch 1024（0.773）相差小於 0.05。
11. **上面的 momentum 吃了虧。** `sgdm` 有偏差修正，前幾步等於全速的純 SGD，所以上限也跟純 SGD 差不多。PyTorch 的 momentum 沒有修正，等於自帶暖身；線性理論給的上限是純 SGD 的 $(1+\beta)/(1-\beta) = 19$ 倍，N = 256 時約 6.3。預測最佳學習率至少是 3，準確率至少 0.5（`sgdm` 最好是 0.377）。
12. **所有優化器共用同一條規律。** 記錄 `global` 與 `tensor` 實際給第一層的累計學習率，代入沒有任何擬合參數的曲率理論，六組設定（各取 5 個 seed 平均）的 `prog1` 預測誤差都小於 0.1。Adam 每個參數的學習率不同，理論不嚴格適用，只報告誤差。

預測 11 成立（學習率 5 時 0.762），代表上面的 momentum 結論要重寫。再補兩個實驗，執行前寫下：

13. **momentum 只是把上限墊高 19 倍，寬度一大仍然不夠。** 用曲率表算出 N = 128、512、1024 的上限 11.2、3.28、1.79，各測 0.4、0.8、1.6 倍。預測三個寬度都是 1.6 倍時崩掉（`fvu` 至少是 0.8 倍時的兩倍）；0.8 倍時的準確率從 N = 128 的 0.75 以上掉到 N = 1024 的 0.3 以下。
14. **momentum 加上較快的第一層可以追平 Adam。** N = 256 時，學習率 3 或 5 的 momentum 再把 $W_1$ 調快 3 或 10 倍，最好的準確率與 Adam（0.866）相差不到 0.05。
