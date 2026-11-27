//go:build unit

package service

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/Wei-Shaw/sub2api/internal/config"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
)

// accountStateRepo 记录所有账号状态写入。
type accountStateRepo struct {
	mockAccountRepoForGemini
	writes []string
}

func (r *accountStateRepo) SetError(_ context.Context, id int64, _ string) error {
	r.writes = append(r.writes, fmt.Sprintf("SetError(%d)", id))
	return nil
}

func (r *accountStateRepo) SetTempUnschedulable(_ context.Context, id int64, _ time.Time, _ string) error {
	r.writes = append(r.writes, fmt.Sprintf("SetTempUnschedulable(%d)", id))
	return nil
}

func (r *accountStateRepo) SetRateLimited(_ context.Context, id int64, _ time.Time) error {
	r.writes = append(r.writes, fmt.Sprintf("SetRateLimited(%d)", id))
	return nil
}

func (r *accountStateRepo) SetModelRateLimit(_ context.Context, id int64, _ string, _ time.Time, _ ...string) error {
	r.writes = append(r.writes, fmt.Sprintf("SetModelRateLimit(%d)", id))
	return nil
}

func (r *accountStateRepo) SetOverloaded(_ context.Context, id int64, _ time.Time) error {
	r.writes = append(r.writes, fmt.Sprintf("SetOverloaded(%d)", id))
	return nil
}

func geminiVertexStateTestAccounts() map[string]*Account {
	return map[string]*Account{
		"service account JSON": {ID: 701, Platform: PlatformGemini, Type: AccountTypeServiceAccount, Status: StatusActive, Schedulable: true,
			Credentials: map[string]any{"service_account_json": `{"client_email":"sa@p.iam.gserviceaccount.com","private_key":"k"}`, "project_id": "p", "location": "us-central1"}},
		"API key": {ID: 702, Platform: PlatformGemini, Type: AccountTypeServiceAccount, Status: StatusActive, Schedulable: true,
			Credentials: map[string]any{"auth_mode": "apikey", "api_key": "k", "location": "us-central1"}},
	}
}

var geminiVertexStateTestErrors = []struct {
	status int
	body   string
}{
	{http.StatusUnauthorized, `{"error":{"code":401,"message":"Request had invalid authentication credentials.","status":"UNAUTHENTICATED"}}`},
	{http.StatusForbidden, `{"error":{"code":403,"message":"Access requires an eligible paid billing account in a supported region.","status":"PERMISSION_DENIED"}}`},
	{http.StatusTooManyRequests, `{"error":{"code":429,"message":"Resource exhausted. Please try again later.","status":"RESOURCE_EXHAUSTED"}}`},
	{http.StatusTooManyRequests, `{"error":{"code":429,"message":"Quota exceeded for aiplatform.googleapis.com/generate_content_requests_per_minute_per_project_per_base_model.","status":"RESOURCE_EXHAUSTED"}}`},
	{http.StatusTooManyRequests, `{"error":{"code":429,"message":"Resource exhausted.","status":"RESOURCE_EXHAUSTED","details":[{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"39s"}]}}`},
	{http.StatusBadRequest, `{"error":{"code":400,"message":"Invalid project resource name projects/x","status":"INVALID_ARGUMENT"}}`},
	{http.StatusInternalServerError, `{"error":{"code":500,"message":"Internal error encountered.","status":"INTERNAL"}}`},
	{http.StatusServiceUnavailable, `{"error":{"code":503,"message":"The service is currently unavailable.","status":"UNAVAILABLE"}}`},
	{529, `overloaded`},
}

func TestGeminiVertexUpstreamErrorsNeverWriteAccountState(t *testing.T) {
	for mode, account := range geminiVertexStateTestAccounts() {
		for _, upstream := range geminiVertexStateTestErrors {
			t.Run(fmt.Sprintf("%s/%d", mode, upstream.status), func(t *testing.T) {
				repo := &accountStateRepo{}
				rateLimit := NewRateLimitService(repo, nil, &config.Config{}, nil, nil)
				svc := &GeminiMessagesCompatService{accountRepo: repo, rateLimitService: rateLimit}
				ctx := context.Background()

				svc.handleGeminiUpstreamError(ctx, account, upstream.status, http.Header{}, []byte(upstream.body))
				require.False(t, rateLimit.HandleUpstreamError(ctx, account, upstream.status, http.Header{}, []byte(upstream.body), "gemini-4-neon"))
				rateLimit.CheckErrorPolicy(ctx, account, upstream.status, []byte(upstream.body), "gemini-4-neon")

				require.Empty(t, repo.writes)
			})
		}
	}
}

func TestGeminiVertexAdminTempUnschedulableRuleStillApplies(t *testing.T) {
	account := geminiVertexStateTestAccounts()["API key"]
	account.Credentials["temp_unschedulable_enabled"] = true
	account.Credentials["temp_unschedulable_rules"] = []any{map[string]any{
		"error_code": float64(403), "keywords": []any{"billing"}, "duration_minutes": float64(5),
	}}
	body := []byte(geminiVertexStateTestErrors[1].body)

	repo := &accountStateRepo{}
	rateLimit := NewRateLimitService(repo, nil, &config.Config{}, nil, nil)
	require.True(t, rateLimit.HandleUpstreamError(context.Background(), account, http.StatusForbidden, http.Header{}, body))
	require.Equal(t, []string{"SetTempUnschedulable(702)"}, repo.writes)

	repo.writes = nil
	require.Equal(t, ErrorPolicyTempUnscheduled, rateLimit.CheckErrorPolicy(context.Background(), account, http.StatusForbidden, body))
	require.Equal(t, []string{"SetTempUnschedulable(702)"}, repo.writes)
}

func TestNonVertexAccountsKeepUpstreamErrorMarking(t *testing.T) {
	forbidden := []byte(geminiVertexStateTestErrors[1].body)
	tests := []struct {
		name    string
		account *Account
		status  int
		want    string
	}{
		{"AI Studio key 403", &Account{ID: 711, Platform: PlatformGemini, Type: AccountTypeAPIKey, Credentials: map[string]any{"api_key": "k"}}, http.StatusForbidden, "SetError(711)"},
		{"Anthropic Vertex 403", &Account{ID: 712, Platform: PlatformAnthropic, Type: AccountTypeServiceAccount, Credentials: map[string]any{"project_id": "p"}}, http.StatusForbidden, "SetError(712)"},
		{"Gemini OAuth 403", &Account{ID: 713, Platform: PlatformGemini, Type: AccountTypeOAuth, Credentials: map[string]any{"access_token": "t"}}, http.StatusForbidden, "SetError(713)"},
		{"AI Studio key 429", &Account{ID: 714, Platform: PlatformGemini, Type: AccountTypeAPIKey, Credentials: map[string]any{"api_key": "k"}}, http.StatusTooManyRequests, "SetRateLimited(714)"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			repo := &accountStateRepo{}
			rateLimit := NewRateLimitService(repo, nil, &config.Config{}, nil, nil)
			svc := &GeminiMessagesCompatService{accountRepo: repo, rateLimitService: rateLimit}
			svc.handleGeminiUpstreamError(context.Background(), tt.account, tt.status, http.Header{}, forbidden)
			require.Equal(t, []string{tt.want}, repo.writes)
		})
	}
}

func TestGeminiForwardNative_VertexKeepsInPlaceRetryWithoutAccountState(t *testing.T) {
	gin.SetMode(gin.TestMode)
	repo := &accountStateRepo{}
	httpStub := &geminiCompatHTTPUpstreamStub{response: &http.Response{
		StatusCode: http.StatusTooManyRequests,
		Header:     http.Header{"Content-Type": []string{"application/json"}},
		Body:       io.NopCloser(strings.NewReader(geminiVertexStateTestErrors[2].body)),
	}}
	cfg := &config.Config{}
	cfg.Gateway.MaxSameAccountRetriesGemini = 1
	svc := &GeminiMessagesCompatService{accountRepo: repo, rateLimitService: NewRateLimitService(repo, nil, cfg, nil, nil), httpUpstream: httpStub, cfg: cfg}
	c, _ := newGeminiNativeTestContext(t)

	_, err := svc.ForwardNative(context.Background(), c, geminiVertexAPIKeyTestAccount(""), "gemini-4-neon", "generateContent", false,
		[]byte(`{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}`))

	var failoverErr *UpstreamFailoverError
	require.True(t, errors.As(err, &failoverErr), "got %v", err)
	require.Equal(t, 2, httpStub.calls, "ForwardNative keeps its in-place retry")
	require.False(t, failoverErr.ReturnUpstreamError)
	require.Empty(t, repo.writes)
}

func TestGeminiForwardNative_VertexProjectConfigErrorIsNotTempUnscheduled(t *testing.T) {
	gin.SetMode(gin.TestMode)
	for _, tt := range []struct {
		name      string
		account   *Account
		wantTemps int
	}{
		{"Vertex", geminiVertexAPIKeyTestAccount(""), 0},
		{"AI Studio key", &Account{ID: 715, Platform: PlatformGemini, Type: AccountTypeAPIKey, Credentials: map[string]any{"api_key": "k"}, Concurrency: 1}, 1},
	} {
		t.Run(tt.name, func(t *testing.T) {
			repo := &accountStateRepo{}
			httpStub := &geminiCompatHTTPUpstreamStub{response: &http.Response{
				StatusCode: http.StatusBadRequest,
				Header:     http.Header{"Content-Type": []string{"application/json"}},
				Body:       io.NopCloser(strings.NewReader(geminiVertexStateTestErrors[5].body)),
			}}
			svc := &GeminiMessagesCompatService{accountRepo: repo, rateLimitService: NewRateLimitService(repo, nil, &config.Config{}, nil, nil), httpUpstream: httpStub, cfg: &config.Config{}}
			c, _ := newGeminiNativeTestContext(t)

			_, err := svc.ForwardNative(context.Background(), c, tt.account, "gemini-2.5-pro", "generateContent", false,
				[]byte(`{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}`))
			var failoverErr *UpstreamFailoverError
			require.True(t, errors.As(err, &failoverErr), "got %v", err)
			require.True(t, failoverErr.RetryableOnSameAccount, "the handler still retries the project config error on the same account")

			(&GatewayService{accountRepo: repo}).TempUnscheduleRetryableError(context.Background(), tt.account.ID, failoverErr)
			temps := 0
			for _, w := range repo.writes {
				if strings.HasPrefix(w, "SetTempUnschedulable") {
					temps++
				}
			}
			require.Equal(t, tt.wantTemps, temps)
		})
	}
}
