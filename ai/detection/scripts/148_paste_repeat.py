"""exp414 ~ 423: 이물 붙이기(scripts/147)를 seed 42 로 한 번 더 비교한다. GPU 필요.

    .venv/bin/python scripts/148_paste_repeat.py train | score
exp414 ~ 418 은 대조군, exp419 ~ 423 은 이물 붙이기다. seed 말고는 모두 scripts/147 과 같다.
이유: seed 123 에서 평균 · 찾은 이물 · 틀린 표시가 모두 나아졌지만 1조 · 5조가 1.0 · 1.3%p 낮아져 기준에 못 미쳤다. seed 만 바꿔도 1%p 쯤 흔들려, 한 번으로는 방법 때문인지 알 수 없다.
정한 것 (결과를 보기 전, 2027-01-02). Test 는 읽지 않는다:
  ① seed 123 의 결과는 섞지 않고 seed 42 끼리만 비교한다. 좋았던 결과를 본 뒤라 섞으면 유리해진다
  ② 낮아졌던 1조 · 5조부터 학습한다. 두 조가 또 낮아지면 ③ 을 넘을 수 없으므로 멈추고, 이 방법은 쓰지 않는다
  ③ 채택 기준은 scripts/147 과 같다: 5개 조 평균 +0.5%p 이상 · 낮아진 조 1개 이하 · 찾은 이물 대조군 - 5개 이상 · 틀린 표시 대조군 이하 · 사진을 다시 뽑아 90% 이상에서 높음
  ④ 통과하면 같은 방법으로 서비스용 모델을 새로 학습해 공식 Val 로 다시 확인한다. 미달이면 seed 를 더 바꿔 보지 않는다
결과: 평균 80.18 → 79.85%, 낮아진 조 2개(3조 · 5조), 다시 뽑아도 높은 비율 32%, 찾은 이물 3,006 → 3,025개, 틀린 표시 331 → 349곳. ③ 미달이라 쓰지 않는다.
     대조군끼리도 seed 만 바꿔 평균 1.6%p, 한 조는 4.8%p 달랐다. 사진을 다시 뽑는 방법은 학습할 때마다 생기는 차이를 걸러내지 못한다
"""
import importlib.util
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
argv, sys.argv = sys.argv, sys.argv[:1]
s = importlib.util.spec_from_file_location("m147", ROOT / "scripts/147_cross_paste_groups.py")
m = importlib.util.module_from_spec(s)
s.loader.exec_module(m)
ORDER, SEED = (1, 5, 2, 3, 4), 42


def train():
    low = 0
    for i, k in enumerate(ORDER):
        name = f"exp{418 + k}_v10_cv{k}_paste_seed{SEED}"
        m.fit(f"exp{413 + k}_v10_cv{k}_seed{SEED}", k, m.OUT / f"pred42_{k}.pkl", SEED)
        m.fit(name, k, m.OUT / f"paste42_{k}.pkl", SEED, m.paster(k))
        low += m.report(name, k, "paste42_", "pred42_")
        if i == 1 and low == 2:
            print("1조 · 5조가 또 낮아져 멈춘다 (정한 것 ②)")
            return


def score():
    m.m145.score("paste42_", "이물 붙이기", "paste_repeat.csv", "pred42_")


if __name__ == "__main__":
    if argv[1:] in (["train"], ["score"]):
        globals()[argv[1]]()
    else:
        sys.exit(__doc__)
