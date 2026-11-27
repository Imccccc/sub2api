//go:build unit

package handler

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/Wei-Shaw/sub2api/internal/config"
	"github.com/Wei-Shaw/sub2api/internal/service"
	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
)

// vertexStateRepo 记录所有账号状态写入；任何一次写入都说明上游错误改变了账号状态。
type vertexStateRepo struct {
	cachedBillingAccountRepo
	mu     sync.Mutex
	writes []string
}

func (r *vertexStateRepo) record(kind string, id int64) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.writes = append(r.writes, fmt.Sprintf("%s(%d)", kind, id))
}

func (r *vertexStateRepo) SetError(_ context.Context, id int64, _ string) error {
	r.record("SetError", id)
	return nil
}

func (r *vertexStateRepo) SetTempUnschedulable(_ context.Context, id int64, _ time.Time, _ string) error {
	r.record("SetTempUnschedulable", id)
	return nil
}

func (r *vertexStateRepo) SetRateLimited(_ context.Context, id int64, _ time.Time) error {
	r.record("SetRateLimited", id)
	return nil
}

func (r *vertexStateRepo) SetModelRateLimit(_ context.Context, id int64, _ string, _ time.Time, _ ...string) error {
	r.record("SetModelRateLimit", id)
	return nil
}

func (r *vertexStateRepo) SetOverloaded(_ context.Context, id int64, _ time.Time) error {
	r.record("SetOverloaded", id)
	return nil
}

func (r *vertexStateRepo) stateWrites() []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	return append([]string(nil), r.writes...)
}

type vertexUpstreamReply struct {
	status int
	body   string
}

// vertexAccountUpstream 按账号返回预设响应：每个账号按顺序取一条，取完后重复最后一条。
type vertexAccountUpstream struct {
	service.HTTPUpstream
	mu      sync.Mutex
	replies map[int64][]vertexUpstreamReply
	calls   map[int64]int
}

func (u *vertexAccountUpstream) Do(req *http.Request, _ string, accountID int64, _ int) (*http.Response, error) {
	_, _ = io.ReadAll(req.Body)
	u.mu.Lock()
	n := u.calls[accountID]
	u.calls[accountID] = n + 1
	replies := u.replies[accountID]
	u.mu.Unlock()
	if len(replies) == 0 {
		return nil, fmt.Errorf("no reply for account %d", accountID)
	}
	if n >= len(replies) {
		n = len(replies) - 1
	}
	return &http.Response{
		StatusCode: replies[n].status,
		Header:     http.Header{"Content-Type": []string{"application/json"}},
		Body:       io.NopCloser(strings.NewReader(replies[n].body)),
	}, nil
}

func (u *vertexAccountUpstream) callCount(accountID int64) int {
	u.mu.Lock()
	defer u.mu.Unlock()
	return u.calls[accountID]
}

const vertexOKBody = `{"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]},"finishReason":"STOP"}],` +
	`"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":1,"totalTokenCount":11}}`

// newVertexUpstreamErrorEnv 构造一个 Gemini 分组，内含 replies 中的 Gemini Vertex（API Key 认证）账号；
// 账号 ID 越小优先级越高。网关、限流与 Gemini 兼容服务共用同一个记录状态写入的仓储，
// Gemini 同账号重试次数与换号次数取生产默认值 4 与 3。
func newVertexUpstreamErrorEnv(t *testing.T, replies map[int64][]vertexUpstreamReply) (*cachedBillingEnv, *vertexAccountUpstream, *vertexStateRepo) {
	t.Helper()
	dir := t.TempDir()
	require.NoError(t, os.WriteFile(filepath.Join(dir, "model_pricing.json"), []byte(`{"gemini-2.5-pro":{
		"litellm_provider":"gemini","mode":"chat","input_cost_per_token":0.00000125,"output_cost_per_token":0.00001}}`), 0o644))
	cfg := &config.Config{}
	cfg.Pricing.DataDir = dir
	cfg.Pricing.UpdateIntervalHours = 100000
	cfg.Default.RateMultiplier = 1
	cfg.Gateway.MaxSameAccountRetriesGemini = 4
	pricing := service.NewPricingService(cfg, nil)
	require.NoError(t, pricing.Initialize())
	billing := service.NewBillingService(cfg, pricing)

	groupID := int64(42)
	group := &service.Group{ID: groupID, Hydrated: true, Platform: service.PlatformGemini, Status: service.StatusActive, RateMultiplier: 1}
	accounts := map[int64]*service.Account{}
	var scheduled []*service.Account
	for id := range replies {
		account := &service.Account{ID: id, Name: fmt.Sprintf("vertex-%d", id), Platform: service.PlatformGemini, Type: service.AccountTypeServiceAccount,
			Credentials: map[string]any{"auth_mode": "apikey", "api_key": "vertex-test-key", "location": "us-central1", "project_id": "vertex-project"},
			Status:      service.StatusActive, Schedulable: true, Concurrency: 5, Priority: int(id - 899),
			AccountGroups: []service.AccountGroup{{AccountID: id, GroupID: groupID}}}
		accounts[id] = account
		scheduled = append(scheduled, account)
	}
	repo := &vertexStateRepo{cachedBillingAccountRepo: cachedBillingAccountRepo{accounts: accounts}}
	userRepo := &cachedBillingUserRepo{balance: 500}
	usage := &cachedBillingUsageRepo{}
	bcs := service.NewBillingCacheService(nil, userRepo, nil, nil, nil, nil, cfg, nil)
	t.Cleanup(bcs.Stop)
	snapshot := service.NewSchedulerSnapshotService(&fakeSchedulerCache{accounts: scheduled}, nil, nil, nil, nil)
	gw := service.NewGatewayService(repo, &fakeGroupRepo{group: group}, usage, nil, userRepo, nil, nil, nil, cfg, snapshot, nil,
		billing, nil, &service.BillingCacheService{}, nil, nil, &service.DeferredService{}, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil)
	upstream := &vertexAccountUpstream{replies: replies, calls: map[int64]int{}}
	rateLimit := service.NewRateLimitService(repo, nil, cfg, nil, nil)
	compat := service.NewGeminiMessagesCompatService(repo, nil, nil, nil, nil, rateLimit, upstream, nil, cfg)
	h := &GatewayHandler{
		gatewayService:           gw,
		billingCacheService:      bcs,
		concurrencyHelper:        NewConcurrencyHelper(service.NewConcurrencyService(&fakeConcurrencyCache{}), SSEPingFormatNone, 0),
		geminiCompatService:      compat,
		maxAccountSwitchesGemini: 3,
	}
	apiKey := &service.APIKey{ID: 7, UserID: 3, GroupID: &groupID, Group: group, Status: service.StatusActive,
		User: &service.User{ID: 3, Concurrency: 10, Balance: 500}}
	return &cachedBillingEnv{h: h, usage: usage, apiKey: apiKey, group: group, accounts: accounts}, upstream, repo
}

func (e *cachedBillingEnv) vertexMessages(body string) *httptest.ResponseRecorder {
	if body == "" {
		body = `{"model":"gemini-2.5-pro","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}`
	}
	return e.serve(http.MethodPost, "/v1/messages", body, nil, e.h.Messages)
}

func TestGeminiVertexMessages_UpstreamErrorReturnsAtOnce(t *testing.T) {
	tests := []struct {
		name       string
		status     int
		body       string
		wantStatus int
		wantType   string
	}{
		{"429", http.StatusTooManyRequests, `{"error":{"code":429,"message":"Resource exhausted. Please try again later.","status":"RESOURCE_EXHAUSTED"}}`, http.StatusTooManyRequests, "rate_limit_error"},
		{"503", http.StatusServiceUnavailable, `{"error":{"code":503,"message":"The service is currently unavailable.","status":"UNAVAILABLE"}}`, http.StatusBadGateway, "overloaded_error"},
		{"500", http.StatusInternalServerError, `{"error":{"code":500,"message":"Internal error encountered.","status":"INTERNAL"}}`, http.StatusBadGateway, "api_error"},
		{"529", 529, `overloaded`, http.StatusServiceUnavailable, "overloaded_error"},
		{"403", http.StatusForbidden, `{"error":{"code":403,"message":"Access requires an eligible paid billing account in a supported region.","status":"PERMISSION_DENIED"}}`, http.StatusBadGateway, "permission_error"},
		{"401", http.StatusUnauthorized, `{"error":{"code":401,"message":"Request had invalid authentication credentials.","status":"UNAUTHENTICATED"}}`, http.StatusBadGateway, "authentication_error"},
		{"400 project config", http.StatusBadRequest, `{"error":{"code":400,"message":"Invalid project resource name projects/x","status":"INVALID_ARGUMENT"}}`, http.StatusBadRequest, "invalid_request_error"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			env, upstream, repo := newVertexUpstreamErrorEnv(t, map[int64][]vertexUpstreamReply{900: {{tt.status, tt.body}}})

			start := time.Now()
			rec := env.vertexMessages("")
			elapsed := time.Since(start)

			require.Less(t, elapsed, time.Second, "no wait inside sub2api")
			require.Equal(t, 1, upstream.callCount(900), "one upstream request")
			require.Equal(t, tt.wantStatus, rec.Code, rec.Body.String())
			require.Equal(t, tt.wantType, gjson.Get(rec.Body.String(), "error.type").String(), rec.Body.String())
			require.Empty(t, repo.stateWrites(), "the account state does not change")
			require.True(t, env.accounts[900].IsSchedulable())
		})
	}
}

func TestGeminiVertexMessages_FailsOverToTheNextAccountAtOnce(t *testing.T) {
	env, upstream, repo := newVertexUpstreamErrorEnv(t, map[int64][]vertexUpstreamReply{
		900: {{http.StatusTooManyRequests, `{"error":{"code":429,"message":"Resource exhausted. Please try again later.","status":"RESOURCE_EXHAUSTED"}}`}},
		901: {{http.StatusOK, vertexOKBody}},
	})

	start := time.Now()
	rec := env.vertexMessages("")
	elapsed := time.Since(start)

	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	require.Equal(t, "ok", gjson.Get(rec.Body.String(), "content.0.text").String())
	require.Equal(t, 1, upstream.callCount(900))
	require.Equal(t, 1, upstream.callCount(901))
	require.Less(t, elapsed, time.Second)
	require.Empty(t, repo.stateWrites())
	require.True(t, env.accounts[900].IsSchedulable())
}

func TestGeminiVertexMessages_SignatureErrorStillRetriesOnce(t *testing.T) {
	env, upstream, repo := newVertexUpstreamErrorEnv(t, map[int64][]vertexUpstreamReply{900: {
		{http.StatusBadRequest, `{"error":{"code":400,"message":"Corrupted thought signature.","status":"INVALID_ARGUMENT"}}`},
		{http.StatusOK, vertexOKBody},
	}})

	rec := env.vertexMessages(`{"model":"gemini-2.5-pro","max_tokens":16,"messages":[{"role":"user","content":"hi"},` +
		`{"role":"assistant","content":[{"type":"thinking","thinking":"plan","signature":"vertex-thought-v1:SIG"},{"type":"text","text":"Hello"}]},` +
		`{"role":"user","content":"again"}]}`)

	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	require.Equal(t, 2, upstream.callCount(900), "the signature-400 downgrade retry still runs")
	require.Empty(t, repo.stateWrites())
}
