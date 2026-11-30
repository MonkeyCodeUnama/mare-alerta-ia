# Maré Alerta — testes do serviço de previsão

O registro JUnit final, de 28/11/2026, contém os 12 testes aprovados. O registro da suíte original contém dois aprovados e uma falha ligada à codificação da fixture no Windows. Os XMLs preservam nomes, contagens, datas e resultados, com omissão de hostname, saídas de processo e pilhas.

Na raiz do repositório, em ambiente virtual Python 3.13.16, instale as dependências e rode:

    python -m pip install -r requirements.txt -r requirements-dev.txt
    python -m pytest -v --junitxml=pytest-resultados.xml

Para integração local, configure IA_API_KEY com uma chave de teste escolhida localmente, configure a mesma chave no backend e execute:

    python -m uvicorn app:app --host 127.0.0.1 --port 8000

O arquivo contrato-java-fastapi.txt registra a previsão obtida pelo cliente Java e a rejeição da chamada sem chave.
