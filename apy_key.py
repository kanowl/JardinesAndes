from inference_sdk import InferenceHTTPClient

client = InferenceHTTPClient(
    api_url="https://detect.roboflow.com",
    api_key="2LC3syt2o33y57cMCOGz"
)

result = client.infer(
    "test.jpg",
    model_id="NOMBRE_DEL_MODELO/VERSION"
)

print(result)

