//go:build unit

package service

import (
	"testing"

	"github.com/stretchr/testify/require"
)

func TestAccountErrorPolicyEligibility(t *testing.T) {
	policyKeys := func(extra map[string]any) map[string]any {
		creds := map[string]any{
			"pool_mode":                  true,
			"pool_mode_retry_count":      float64(2),
			"custom_error_codes_enabled": true,
			"custom_error_codes":         []any{float64(429)},
		}
		for k, v := range extra {
			creds[k] = v
		}
		return creds
	}
	tests := []struct {
		name        string
		account     *Account
		wantPool    bool
		wantCustom  bool
		wantRetries int
	}{
		{"gemini vertex service account JSON", &Account{Platform: PlatformGemini, Type: AccountTypeServiceAccount, Credentials: policyKeys(nil)}, true, true, 2},
		{"gemini vertex api key", &Account{Platform: PlatformGemini, Type: AccountTypeServiceAccount, Credentials: policyKeys(map[string]any{"auth_mode": "apikey"})}, true, true, 2},
		{"gemini vertex without policy keys", &Account{Platform: PlatformGemini, Type: AccountTypeServiceAccount, Credentials: map[string]any{"auth_mode": "apikey"}}, false, false, defaultPoolModeRetryCount},
		{"gemini vertex with nil credentials", &Account{Platform: PlatformGemini, Type: AccountTypeServiceAccount}, false, false, defaultPoolModeRetryCount},
		{"anthropic vertex service account", &Account{Platform: PlatformAnthropic, Type: AccountTypeServiceAccount, Credentials: policyKeys(nil)}, false, false, defaultPoolModeRetryCount},
		{"gemini api key", &Account{Platform: PlatformGemini, Type: AccountTypeAPIKey, Credentials: policyKeys(nil)}, true, true, 2},
		{"openai api key", &Account{Platform: PlatformOpenAI, Type: AccountTypeAPIKey, Credentials: policyKeys(nil)}, true, true, 2},
		{"anthropic bedrock", &Account{Platform: PlatformAnthropic, Type: AccountTypeBedrock, Credentials: policyKeys(nil)}, true, false, 2},
		{"gemini oauth", &Account{Platform: PlatformGemini, Type: AccountTypeOAuth, Credentials: policyKeys(nil)}, false, false, defaultPoolModeRetryCount},
		{"openai oauth", &Account{Platform: PlatformOpenAI, Type: AccountTypeOAuth, Credentials: policyKeys(nil)}, false, false, defaultPoolModeRetryCount},
		{"antigravity oauth", &Account{Platform: PlatformAntigravity, Type: AccountTypeOAuth, Credentials: policyKeys(nil)}, false, false, defaultPoolModeRetryCount},
		{"antigravity upstream", &Account{Platform: PlatformAntigravity, Type: AccountTypeUpstream, Credentials: policyKeys(nil)}, false, false, defaultPoolModeRetryCount},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			require.Equal(t, tt.wantPool, tt.account.IsPoolMode(), "IsPoolMode")
			require.Equal(t, tt.wantCustom, tt.account.IsCustomErrorCodesEnabled(), "IsCustomErrorCodesEnabled")
			require.Equal(t, tt.wantRetries, tt.account.GetPoolModeRetryCount(), "GetPoolModeRetryCount")
			require.Equal(t, !tt.wantCustom, tt.account.ShouldHandleErrorCode(403), "ShouldHandleErrorCode(403)")
			require.True(t, tt.account.ShouldHandleErrorCode(429), "ShouldHandleErrorCode(429)")
		})
	}
}
