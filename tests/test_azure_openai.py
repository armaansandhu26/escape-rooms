import pytest

from motiverooms.azure_openai import (
    AzureOpenAIConfigError,
    AzureOpenAISettings,
    _normalize_base_url,
)


def test_normalize_responses_url_to_v1_base() -> None:
    assert (
        _normalize_base_url(
            "https://armaan-foundry.services.ai.azure.com/openai/v1/responses"
        )
        == "https://armaan-foundry.services.ai.azure.com/openai/v1/"
    )


def test_settings_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key")
    monkeypatch.setenv(
        "AZURE_OPENAI_BASE_URL",
        "https://example.services.ai.azure.com/openai/v1/",
    )
    monkeypatch.setenv("AZURE_OPENAI_MODEL", "gpt-5.4-mini")
    settings = AzureOpenAISettings.from_env()
    assert settings.model == "gpt-5.4-mini"
    assert settings.api_key == "test-key"


def test_settings_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
    with pytest.raises(AzureOpenAIConfigError):
        AzureOpenAISettings.from_env()


def retry_client(monkeypatch, outcomes, max_calls=20):
    from types import SimpleNamespace
    from motiverooms.azure_openai import AzureResponsesClient
    from motiverooms.telemetry import RequestBudget

    client = AzureResponsesClient(AzureOpenAISettings('test', 'https://example.com/', 'test'),
                                  budget=RequestBudget(max_calls=max_calls, max_tokens=100000))
    requests = []
    delays = []

    def create(**kwargs):
        requests.append(kwargs)
        value = outcomes.pop(0)
        if isinstance(value, Exception):
            raise value
        return SimpleNamespace(output_text='ok', output=[], status='completed',
                               usage={'input_tokens': 10, 'output_tokens': 1, 'total_tokens': 11})

    client._client = SimpleNamespace(responses=SimpleNamespace(create=create))
    monkeypatch.setattr('motiverooms.azure_openai.sleep', delays.append)
    return client, requests, delays


def test_connection_retry_preserves_request_and_accounts_each_attempt(monkeypatch):
    from types import SimpleNamespace
    from openai import APIConnectionError, APITimeoutError
    request = SimpleNamespace(method='POST', url='https://example.com/')
    client, requests, delays = retry_client(monkeypatch, [APIConnectionError(request=request),
                                                         APITimeoutError(request=request), None])
    result = client.complete_agent(instructions='test', input_items=[], tools=[])
    assert result.text == 'ok'
    assert len(requests) == len(client.calls) == client.budget.calls == 3
    assert requests[0] == requests[1] == requests[2]
    assert len(delays) == 2
    assert client.calls[0]['usage'] is None
    assert client.budget.tokens > 11
    assert client.budget.reserved_tokens == 0


@pytest.mark.parametrize('status,attempts', [(400, 1), (401, 1), (429, 5), (500, 5)])
def test_status_retry_is_bounded_and_selective(monkeypatch, status, attempts):
    from types import SimpleNamespace
    from openai import APIStatusError
    error = APIStatusError('test', response=SimpleNamespace(status_code=status, headers={}, request=SimpleNamespace(method='POST', url='https://example.com/')), body=None)
    client, requests, delays = retry_client(monkeypatch, [error] * 5)
    with pytest.raises(APIStatusError):
        client.complete(instructions='test', user_input='test')
    assert len(requests) == client.budget.calls == attempts
    assert len(delays) == attempts - 1


def test_retry_respects_shared_budget(monkeypatch):
    from types import SimpleNamespace
    from openai import APIConnectionError
    from motiverooms.telemetry import BudgetExceeded
    error = APIConnectionError(request=SimpleNamespace(method='POST', url='https://example.com/'))
    client, requests, _ = retry_client(monkeypatch, [error, None], max_calls=1)
    with pytest.raises(BudgetExceeded):
        client.complete(instructions='test', user_input='test')
    assert len(requests) == 1
