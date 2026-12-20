"""Tests for openpilot/tools/lib/auth.py - OAuth authentication utilities."""

import io
from urllib.parse import urlparse

import pytest

from openpilot.tools.lib.auth import (
  ClientRedirectHandler,
  ClientRedirectServer,
  auth_redirect_link,
)


class TestAuthRedirectLink:
  """Test auth_redirect_link function."""

  # fork: upstream made the local callback port an explicit argument
  PORT = 9090

  def test_google_redirect(self):
    """Test Google OAuth redirect URL."""
    url = auth_redirect_link('google', self.PORT)

    assert urlparse(url).hostname == 'accounts.google.com'
    assert 'client_id=' in url
    assert 'scope=' in url
    assert 'redirect_uri=' in url

  def test_github_redirect(self):
    """Test GitHub OAuth redirect URL."""
    url = auth_redirect_link('github', self.PORT)

    assert 'github.com/login/oauth/authorize' in url
    assert 'client_id=' in url
    assert 'scope=' in url

  def test_apple_redirect(self):
    """Test Apple OAuth redirect URL."""
    url = auth_redirect_link('apple', self.PORT)

    assert 'appleid.apple.com/auth/authorize' in url
    assert 'client_id=' in url
    assert 'response_mode=' in url

  def test_unsupported_method_raises(self):
    """Test unsupported method raises KeyError."""
    with pytest.raises(KeyError):
      auth_redirect_link('unsupported', self.PORT)


def make_server():
  return ClientRedirectServer(('localhost', 0), ClientRedirectHandler)


def make_handler(mocker, server, path):
  handler = ClientRedirectHandler.__new__(ClientRedirectHandler)
  handler.path = path
  handler.requestline = f'GET {path} HTTP/1.1'
  handler.request_version = 'HTTP/1.1'
  handler.server = server
  handler.client_address = ('127.0.0.1', 12345)
  handler.wfile = io.BytesIO()
  send_response = mocker.patch.object(handler, 'send_response')
  mocker.patch.object(handler, 'send_header')
  mocker.patch.object(handler, 'end_headers')
  return handler, send_response


class TestClientRedirectServer:
  """Test ClientRedirectServer class."""

  def test_query_params_default(self):
    """Test query_params starts empty on each server instance."""
    with make_server() as server:
      assert server.query_params == {}


class TestClientRedirectHandler:
  """Test ClientRedirectHandler class."""

  def test_do_get_non_auth_path(self, mocker):
    """Test do_GET with non-auth path returns 204."""
    with make_server() as server:
      handler, send_response = make_handler(mocker, server, '/favicon.ico')
      handler.do_GET()

      send_response.assert_called_once_with(204)
      assert server.query_params == {}

  def test_do_get_auth_path(self, mocker):
    """Test do_GET with auth path stores query params."""
    with make_server() as server:
      handler, send_response = make_handler(mocker, server, '/auth?code=abc123&provider=g')
      handler.do_GET()

      send_response.assert_called_once_with(200)
      assert server.query_params == {'code': ['abc123'], 'provider': ['g']}

  def test_do_get_keeps_first_callback(self, mocker):
    """Test a second callback cannot replace the first received result."""
    with make_server() as server:
      handler, _ = make_handler(mocker, server, '/auth?code=first&provider=g')
      handler.do_GET()
      handler, _ = make_handler(mocker, server, '/auth?code=second&provider=g')
      handler.do_GET()

      assert server.query_params == {'code': ['first'], 'provider': ['g']}

  def test_do_get_ignores_callback_without_result(self, mocker):
    """Test an /auth request with neither code nor error is not stored."""
    with make_server() as server:
      handler, send_response = make_handler(mocker, server, '/auth?foo=bar')
      handler.do_GET()

      send_response.assert_called_once_with(200)
      assert server.query_params == {}

  def test_log_message_suppressed(self, mocker):
    """Test log_message does nothing (suppresses output)."""
    handler = ClientRedirectHandler.__new__(ClientRedirectHandler)

    # Should not raise and should not output anything
    handler.log_message("test message")


class TestLogin:
  """Test login function with mocking."""

  @staticmethod
  def _mock_flow(mocker, query_params):
    from openpilot.tools.lib import auth

    # fork: upstream opens the browser with xdg-open/open instead of the webbrowser module
    browser = mocker.MagicMock()
    browser.poll.return_value = None
    mocker.patch.object(auth.subprocess, 'Popen', return_value=browser)

    mock_server = mocker.MagicMock()
    mock_server.__enter__.return_value = mock_server
    mock_server.server_port = 9090
    mock_server.query_params = query_params
    mocker.patch.object(auth, 'ClientRedirectServer', return_value=mock_server)

    mock_api = mocker.MagicMock()
    mocker.patch.object(auth, 'CommaApi', return_value=mock_api)
    mock_set_token = mocker.patch.object(auth, 'set_token')
    return auth, mock_api, mock_set_token

  def test_login_success(self, mocker):
    """Test successful login flow."""
    auth, mock_api, mock_set_token = self._mock_flow(mocker, {'code': ['authcode123'], 'provider': ['g']})
    mock_api.post.return_value = {'access_token': 'token123'}

    assert auth.login('google') == {"success": True}

    mock_set_token.assert_called_once_with('token123')

  def test_login_api_error(self, mocker):
    """Test login reports an error status and saves nothing when the API fails."""
    from openpilot.tools.lib.api import APIError

    auth, mock_api, mock_set_token = self._mock_flow(mocker, {'code': ['authcode123'], 'provider': ['g']})
    mock_api.post.side_effect = APIError("API failed")

    result = auth.login('google')

    assert "error" in result and "success" not in result
    mock_set_token.assert_not_called()

  def test_login_wrong_provider(self, mocker):
    """Test a callback from a different provider than requested is rejected."""
    auth, mock_api, mock_set_token = self._mock_flow(mocker, {'code': ['authcode123'], 'provider': ['h']})

    assert auth.login('google') == {"error": "Invalid sign-in response. Please try again."}

    mock_api.post.assert_not_called()
    mock_set_token.assert_not_called()

  def test_login_declined(self, mocker):
    """Test an error callback ends the flow without saving a token."""
    auth, _, mock_set_token = self._mock_flow(mocker, {'error': ['access_denied']})

    assert "error" in auth.login('google')
    mock_set_token.assert_not_called()

  def test_login_missing_token(self, mocker):
    """Test a response without an access token is not saved."""
    auth, mock_api, mock_set_token = self._mock_flow(mocker, {'code': ['authcode123'], 'provider': ['g']})
    mock_api.post.return_value = {}

    assert "error" in auth.login('google')
    mock_set_token.assert_not_called()
