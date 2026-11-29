"""서버를 별도로 켜지 않고 API가 올바르게 작동하는지 확인."""
from fastapi.testclient import TestClient
from app import app, bundle

client = TestClient(app)
assert client.get('/').status_code == 200
assert client.get('/health').json()['status'] == 'ok'
assert client.get('/api/schema').status_code == 200
for sample in bundle['samples']:
    response = client.post('/api/predict', json=sample['values'])
    assert response.status_code == 200, response.text
    data = response.json()
    assert abs(data['score'] - sample['expected']) < 1e-10
    assert data['high_risk'] == (sample['expected'] >= bundle['threshold'])
    print(sample['name'], ':', round(data['score']*100, 2), '% |', data['type'], '|', data['card'] or '제안 보류')
# 입력 누락 및 범위 오류 검증
assert client.post('/api/predict', json={}).status_code == 422
bad = bundle['samples'][0]['values'].copy()
bad['총 결제 횟수'] = -1
assert client.post('/api/predict', json=bad).status_code == 422
print('API 검증 통과: 화면, 서버 상태, 스키마, 예측 점수 3개, 잘못된 입력 2개')
