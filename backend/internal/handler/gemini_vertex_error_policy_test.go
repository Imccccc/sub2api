//go:build unit

package handler

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/Wei-Shaw/sub2api/internal/config"
	"github.com/Wei-Shaw/sub2api/internal/service"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
)

const vertexForbiddenBody = `{"error":{"code":403,"message":"Permission denied on resource project.","status":"PERMISSION_DENIED"}}`

// vertexErrorUpstream 每次请求都返回同一个上游错误。
type vertexErrorUpstream struct {
	service.HTTPUpstream
	mu     sync.Mutex
	status int
	body   string
	calls  int
}

func (u *vertexErrorUpstream) Do(req *http.Request, _ string, _ int64, _ int) (*http.Response, error) {
	_, _ = io.ReadAll(req.Body)
	u.mu.Lock()
	u.calls++
	u.mu.Unlock()
	return &http.Response{
		StatusCode: u.status,
		Header:     http.Header{"Content-Type": []string{"application/json"}},
		Body:       io.NopCloser(strings.NewReader(u.body)),
	}, nil
}

func (u *vertexErrorUpstream) callCount() int {
	u.mu.Lock()
	defer u.mu.Unlock()
	return u.calls
}

// vertexPolicyAccountRepo 记录账号状态标记。
type vertexPolicyAccountRepo struct {
	cachedBillingAccountRepo
	mu               sync.Mutex
	setErrorCalls    int
	rateLimitedCalls int
}

func (r *vertexPolicyAccountRepo) SetError(_ context.Context, _ int64, _ string) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.setErrorCalls++
	return nil
}

func (r *vertexPolicyAccountRepo) SetRateLimited(_ context.Context, _ int64, _ time.Time) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.rateLimitedCalls++
	return nil
}

func (r *vertexPolicyAccountRepo) marks() (setError, rateLimited int) {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.setErrorCalls, r.rateLimitedCalls
}

// newVertexPolicyEnv 构造只含一个 Gemini Vertex（API Key 认证）账号 900 的分组，
// 账号凭据追加 policy 中的错误策略键；上游对每次请求返回 status/body。
func newVertexPolicyEnv(t *testing.T, status int, body string, policy map[string]any) (*cachedBillingEnv, *vertexErrorUpstream, *vertexPolicyAccountRepo) {
	t.Helper()
	env := newCachedBillingEnv(t, 500, 900)
	account := env.accounts[900]
	account.Type = service.AccountTypeServiceAccount
	account.Credentials = map[string]any{
		"auth_mode":  "apikey",
		"api_key":    "vertex-test-key",
		"location":   "us-central1",
		"project_id": "vertex-project",
	}
	for k, v := range policy {
		account.Credentials[k] = v
	}
	upstream := &vertexErrorUpstream{status: status, body: body}
	repo := &vertexPolicyAccountRepo{cachedBillingAccountRepo: cachedBillingAccountRepo{accounts: env.accounts}}
	rateLimit := service.NewRateLimitService(repo, nil, &config.Config{}, nil, nil)
	env.h.geminiCompatService = service.NewGeminiMessagesCompatService(repo, nil, nil, nil, nil, rateLimit, upstream, nil, &config.Config{})
	return env, upstream, repo
}

type vertexPolicyEndpoint struct {
	name string
	call func(e *cachedBillingEnv) *httptest.ResponseRecorder
}

var vertexPolicyEndpoints = []vertexPolicyEndpoint{
	{"messages", func(e *cachedBillingEnv) *httptest.ResponseRecorder {
		return e.serve(http.MethodPost, "/v1/messages",
			`{"model":"gemini-2.5-pro","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}`,
			nil, e.h.Messages)
	}},
	{"v1beta", func(e *cachedBillingEnv) *httptest.ResponseRecorder {
		return e.serve(http.MethodPost, "/v1beta/models/gemini-2.5-pro:generateContent",
			`{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}`,
			gin.Params{{Key: "modelAction", Value: "/gemini-2.5-pro:generateContent"}}, e.h.GeminiV1BetaModels)
	}},
}

func TestGeminiVertexErrorPolicy(t *testing.T) {
	tests := []struct {
		name            string
		status          int
		body            string
		policy          map[string]any
		wantCalls       int
		wantSetError    int
		wantRateLimited int
		wantClient      int
	}{
		{
			name:   "pool mode 403 retries on the same account and never marks it",
			status: http.StatusForbidden, body: vertexForbiddenBody,
			policy:    map[string]any{"pool_mode": true, "pool_mode_retry_count": float64(2)},
			wantCalls: 3, wantClient: http.StatusBadGateway,
		},
		{
			name:   "no policy keeps today's behaviour: one 403 marks the account error",
			status: http.StatusForbidden, body: vertexForbiddenBody,
			wantCalls: 1, wantSetError: 1, wantClient: http.StatusBadGateway,
		},
		{
			name:   "pool mode off with retry keys set is still today's behaviour",
			status: http.StatusForbidden, body: vertexForbiddenBody,
			policy:    map[string]any{"pool_mode": false, "pool_mode_retry_count": float64(2)},
			wantCalls: 1, wantSetError: 1, wantClient: http.StatusBadGateway,
		},
		{
			name:   "custom error codes without 403 do not mark the account on 403",
			status: http.StatusForbidden, body: vertexForbiddenBody,
			policy:    map[string]any{"custom_error_codes_enabled": true, "custom_error_codes": []any{float64(429)}},
			wantCalls: 1, wantClient: http.StatusBadGateway,
		},
		{
			name:   "custom error codes with 403 mark the account on 403",
			status: http.StatusForbidden, body: vertexForbiddenBody,
			policy:    map[string]any{"custom_error_codes_enabled": true, "custom_error_codes": []any{float64(403)}},
			wantCalls: 1, wantSetError: 1, wantClient: http.StatusBadGateway,
		},
		{
			name:   "custom error codes with 429 rate-limit the account on 429",
			status: http.StatusTooManyRequests, body: `{"error":{"code":429,"message":"Quota exceeded for aiplatform.googleapis.com/generate_content_requests_per_minute_per_project_per_base_model.","status":"RESOURCE_EXHAUSTED"}}`,
			policy:    map[string]any{"custom_error_codes_enabled": true, "custom_error_codes": []any{float64(429)}},
			wantCalls: 1, wantRateLimited: 1, wantClient: http.StatusTooManyRequests,
		},
	}
	for _, endpoint := range vertexPolicyEndpoints {
		for _, tt := range tests {
			t.Run(endpoint.name+"/"+tt.name, func(t *testing.T) {
				env, upstream, repo := newVertexPolicyEnv(t, tt.status, tt.body, tt.policy)

				rec := endpoint.call(env)

				require.Equal(t, tt.wantClient, rec.Code, rec.Body.String())
				require.Contains(t, rec.Body.String(), `"error"`)
				require.Equal(t, tt.wantCalls, upstream.callCount(), "upstream requests")
				setError, rateLimited := repo.marks()
				require.Equal(t, tt.wantSetError, setError, "SetError calls")
				require.Equal(t, tt.wantRateLimited, rateLimited, "SetRateLimited calls")
			})
		}
	}
}
