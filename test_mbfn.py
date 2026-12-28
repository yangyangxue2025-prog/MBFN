"""Synthetic consistency checks. Run with python test_mbfn.py."""
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
import numpy as np
import torch

torch.set_num_threads(2)
root = Path(__file__).parent
train = run_path(str(root / "train and test"))
utils = run_path(str(root / "utils"))
s = np.array([0., 1., 5., 10., 11.])
assert utils["speed_state"](s).tolist() == [0, 1, 2, 2, 3]
x = np.column_stack([np.arange(5)*3600, s, s, s, [359, 1, 31, 91, 181]])
seq, mask, stats = utils["features"](x)
assert seq.shape == (256, 12) and mask.sum() == 5 and not seq[5:].any()
assert stats.shape == (68,) and np.isfinite(stats).all()
np.testing.assert_allclose(stats[51:54], [.6, .4, .2])
np.testing.assert_allclose(stats[-2:], [.75, .25])
np.testing.assert_allclose(seq[:5, 11], [0, 0, 0, 0, 1])
np.testing.assert_allclose(seq[1, 8], 2/180)
long = np.zeros((300, 5))
long[:, 0] = np.arange(300)
long[-1, 3] = 15
a, m, f = utils["features"](long)
assert a[-1, -1] == 1 and m.all() and f[0] == 300 and f[7] == 1/300
for n, expected in [(900, [2520, 540, 540]), (600, [1964, 216, 220])]:
    groups = train["split"](np.repeat(np.arange(4), n), n == 600)
    assert list(map(len, groups)) == expected
    assert len(set(np.concatenate(groups))) == n*4
_, params = train["preprocess"](np.array([[1.], [3.], [np.nan], [100.]]), [0, 1, 2])
assert params["mean"][0] == 2 and params["median"][0] == 2

model = train["MBFN"](12, 68).eval()
with torch.no_grad():
    for param in model.attention.parameters():
        param.zero_()
    inputs = torch.tensor(seq)[None], torch.tensor(mask)[None], torch.zeros(1, 68)
    out, info = model(*inputs, return_details=True)
    assert out.shape == (1, 4) and info["gate"].shape == (1, 128)
    assert torch.equal(info["attention"], inputs[1].float() * .5)
    g = info["gate"]
    torch.testing.assert_close(info["fused"], g*info["motion"] + (1-g)*info["statistics"])
    inputs[0][:, 5:] = 99
    torch.testing.assert_close(out, model(*inputs))

with TemporaryDirectory() as tmp:
    csv = Path(tmp) / "toy.csv"
    file = Path(tmp) / "weights.pt"
    with csv.open("w") as stream:
        print("vessel_id,label,timestamp,lat,lon,sog,cog", file=stream)
        for i in range(40):
            for row in x:
                print(i, i%4, *row, sep=",", file=stream)
    result = train["fit"](*train["read_tracks"](csv), epochs=2, save=file)
    assert 0 <= result["macro_f1"] <= 1
    model.load_state_dict(torch.load(file, map_location="cpu", weights_only=True)["model"])
print("Synthetic checks passed.")

ref = torch.arange(8.).reshape(-1, 1)
z = torch.tensor([[0.], [1.], [2.], [3.]])
torch.testing.assert_close(train["distances"](ref, z)[0], torch.tensor(3., dtype=torch.float64))
limits = train["calibrate"](ref, z, torch.arange(4))
torch.testing.assert_close(limits, train["distances"](ref, z))
batch = run_path(str(root / "data_example"))["example_batch"]()
assert train["predict"](model, [batch], "cpu")[1].shape == (4,)
print("Review and example checks passed.")

scores = torch.arange(100.).reshape(-1, 1).repeat(4, 1)
cut = train["calibrate"](ref, scores, torch.arange(4).repeat_interleave(100))
assert (train["distances"](ref, scores[:100]) > cut[0]).sum() == 2
print("Class-specific calibration passed.")
