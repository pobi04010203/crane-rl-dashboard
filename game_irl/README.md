# Game IRL

일반 사용자 또는 전문가에게 배포되는 크레인 게임 기반 IRL 영역입니다.

- `human_play.py`: 게임 세션, step/undo/submit, play 저장
- `irl_from_plays.py`: human play demonstration과 AI baseline pool을 이용한 Conditional MaxEnt IRL
- `compare_irl_runs.py`: IRL prior 적용 전/후 auto-reward run 비교
- `cross_validate_irl.py`: 7차원 IRL reward coefficient CI와 auto-reward 결과 상호 검증

이 영역은 사람 의사결정 데이터를 모아 Crane DB에 IRL prior로 저장하는 것이 목적입니다.
