import requests

response = requests.post('http://host.docker.internal:11434/api/generate', json={
    'model': 'llama3.1:8b',
    'prompt': 'Describe this driving scene',
    'stream': False
})
print(response.json()['response'])