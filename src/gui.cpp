#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include "game.hpp"
#include "learning.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <random>
#include <exception>
#include <memory>
#include <string>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {
constexpr int cell_size = 13, board_size = 40 * cell_size, board_x = 24, board_y = 86;
constexpr int panel_x = 568, panel_w = 496, client_w = 1088, client_h = 712;
constexpr UINT_PTR timer_id = 1;
constexpr int id_pause = 101, id_restart = 102, id_slower = 103, id_faster = 104, id_mode = 105, id_snake = 106, id_learn = 107;
const COLORREF snake_colors[] = {RGB(238, 80, 80), RGB(74, 155, 255), RGB(87, 210, 119), RGB(255, 164, 69)};
struct App {
    Models models;
    Game game{42};
    bool paused = false, parallel = false, learning = false, learning_loaded = false;
    OnlineLearner learner;
    const std::string learning_path = "learning_progress/online_biases_v1.txt";
    int delay_ms = 120, turns = 0, selected = 0;
    unsigned seed = 42;
    std::array<Trace, 4> traces{};
    std::array<bool, 4> trace_valid{};
    std::array<int, 4> chosen{};
    double inference_ms = 0;
    HWND pause_button = nullptr, mode_button = nullptr, learn_button = nullptr;
    explicit App(const std::string& path) : models(path) { seed = std::random_device{}(); game.reset(seed); }
};
std::unique_ptr<App> app;

COLORREF mix(COLORREF a, COLORREF b, float t) {
    t = std::clamp(t, 0.0f, 1.0f);
    return RGB(static_cast<int>(GetRValue(a) * (1-t) + GetRValue(b) * t),
               static_cast<int>(GetGValue(a) * (1-t) + GetGValue(b) * t),
               static_cast<int>(GetBValue(a) * (1-t) + GetBValue(b) * t));
}
void rectangle(HDC dc, int l, int t, int r, int b, COLORREF color) {
    RECT rect{l,t,r,b}; HBRUSH brush = CreateSolidBrush(color); FillRect(dc, &rect, brush); DeleteObject(brush);
}
void rounded(HDC dc, int l, int t, int r, int b, int radius, COLORREF fill, COLORREF border) {
    HBRUSH brush = CreateSolidBrush(fill); HPEN pen = CreatePen(PS_SOLID, 1, border);
    HGDIOBJ old_b = SelectObject(dc, brush), old_p = SelectObject(dc, pen);
    RoundRect(dc, l, t, r, b, radius, radius);
    SelectObject(dc, old_b); SelectObject(dc, old_p); DeleteObject(brush); DeleteObject(pen);
}
void text(HDC dc, int x, int y, const std::string& value, int size = 13,
          COLORREF color = RGB(221,233,237), int weight = FW_NORMAL) {
    HFONT f = CreateFontA(-size,0,0,0,weight,FALSE,FALSE,FALSE,DEFAULT_CHARSET,OUT_DEFAULT_PRECIS,
                         CLIP_DEFAULT_PRECIS,CLEARTYPE_QUALITY,DEFAULT_PITCH | FF_SWISS,"Segoe UI");
    HGDIOBJ old = SelectObject(dc, f); SetBkMode(dc, TRANSPARENT); SetTextColor(dc, color);
    TextOutA(dc,x,y,value.c_str(),static_cast<int>(value.size())); SelectObject(dc,old); DeleteObject(f);
}
void disc(HDC dc, int x, int y, int radius, COLORREF fill, COLORREF outline) {
    HBRUSH brush=CreateSolidBrush(fill); HPEN pen=CreatePen(PS_SOLID,1,outline);
    HGDIOBJ b=SelectObject(dc,brush), p=SelectObject(dc,pen);
    Ellipse(dc,x-radius,y-radius,x+radius+1,y+radius+1);
    SelectObject(dc,b); SelectObject(dc,p); DeleteObject(brush); DeleteObject(pen);
}
void edge(HDC dc, int x1, int y1, int x2, int y2, COLORREF color) {
    HPEN pen=CreatePen(PS_SOLID,1,color); HGDIOBJ old=SelectObject(dc,pen);
    MoveToEx(dc,x1,y1,nullptr); LineTo(dc,x2,y2); SelectObject(dc,old); DeleteObject(pen);
}
void draw_cell(HDC dc, Cell p, COLORREF color, bool head = false) {
    int x=board_x+p.first*cell_size, y=board_y+(39-p.second)*cell_size;
    rounded(dc,x+1,y+1,x+cell_size,y+cell_size, head ? 6 : 4,color,color);
    if(head) disc(dc,x+cell_size/2,y+cell_size/2,2,RGB(245,255,252),RGB(245,255,252));
}
void network_panel(HDC dc) {
    const int x=panel_x, y=195, id=app->selected;
    const COLORREF muted=RGB(135,158,170), accent=snake_colors[id];
    rounded(dc,x,y,x+panel_w,y+340,18,RGB(19,31,44),RGB(42,60,74));
    text(dc,x+18,y+15,"NEURAL ACTIVITY",17,RGB(231,242,244),FW_BOLD);
    text(dc,x+18,y+39,"SNAKE " + std::to_string(id) + "  /  " + (app->game.snakes[id].alive ? "LIVE" : "LAST DECISION"),11,accent,FW_BOLD);
    text(dc,x+285,y+20,"27  >  64  >  32  >  4",12,muted,FW_SEMIBOLD);
    if(!app->trace_valid[id]) { text(dc,x+18,y+100,"Waiting for a decision...",14,muted); return; }
    const Trace& t=app->traces[id];
    const int xs[]={x+52,x+150,x+250,x+351};
    const int counts[]={6,6,6,4};
    const int indexes[4][6]={{0,5,10,15,20,25},{0,12,24,36,48,60},{0,6,12,18,24,30},{0,1,2,3,0,0}};
    const char* titles[]={"INPUT", "HIDDEN 1", "HIDDEN 2", "OUTPUT"};
    const char* sizes[]={"27 features", "64 ReLU", "32 ReLU", "4 values"};
    for(int l=0;l<4;++l){ text(dc,xs[l]-24,y+68,titles[l],10,muted,FW_BOLD); text(dc,xs[l]-26,y+82,sizes[l],10,RGB(103,126,139)); }
    auto ny=[&](int layer,int n){return y+119+n*(layer==3?29:20);};
    // Lines are the actual weights connecting the displayed sampled neurons.
    for(int layer=0;layer<3;++layer){
        const auto& weights=app->models.models[id].layers[layer];
        for(int a=0;a<counts[layer];++a)for(int b=0;b<counts[layer+1];++b){
            float w=weights.weights[indexes[layer][a]*weights.outputs+indexes[layer+1][b]];
            float strength=std::min(1.0f,std::abs(w)*3.0f);
            COLORREF c=mix(RGB(34,49,62),w<0?RGB(132,77,111):RGB(47,126,124),strength*0.65f);
            edge(dc,xs[layer],ny(layer,a),xs[layer+1],ny(layer+1,b),c);
        }
    }
    for(int l=0;l<4;++l)for(int n=0;n<counts[l];++n){
        int index=indexes[l][n]; float v=l==0?t.input[index]:l==1?t.hidden1[index]:l==2?t.hidden2[index]:t.q[index];
        float strength=std::min(1.0f,std::abs(v)/3.0f);
        COLORREF color=mix(RGB(45,63,75),v<0?RGB(202,122,164):RGB(88,224,187),0.20f+0.80f*strength);
        disc(dc,xs[l],ny(l,n),l==3?7:6,color,mix(color,RGB(235,255,248),0.3f));
        if(l==3){ const char* names[]={"UP","DOWN","LEFT","RIGHT"}; char buf[48];
            std::snprintf(buf,sizeof(buf),"%s  %+.2f%s",names[n],v,app->chosen[id]==n?"  <":"");
            text(dc,xs[l]+15,ny(l,n)-8,buf,11,app->chosen[id]==n?RGB(255,216,117):RGB(206,221,224),app->chosen[id]==n?FW_BOLD:FW_NORMAL);
        }
    }
    rectangle(dc,x+16,y+249,x+panel_w-16,y+250,RGB(43,61,72));
    text(dc,x+18,y+260,"Actual sampled neurons and connections",12,RGB(185,205,210));
    text(dc,x+18,y+280,"Brighter = stronger activation  |  Output = raw Q",11,muted);
    text(dc,x+18,y+300,app->learning?"Learning may adjust or explore the selected action.":"The selected valid action has the highest Q-value.",11,muted);
}
void draw(HDC dc) {
    const COLORREF bg=RGB(11,20,29), muted=RGB(133,156,169), pale=RGB(224,239,240);
    rectangle(dc,0,0,client_w,client_h,bg);
    rectangle(dc,0,0,client_w,65,RGB(16,29,39));
    rectangle(dc,0,64,client_w,65,RGB(43,66,77));
    text(dc,24,12,"NEURO",23,RGB(107,230,195),FW_BOLD); text(dc,104,12,"SNAKE",23,pale,FW_BOLD);
    text(dc,24,40,"FOUR AGENTS  /  ONE SHARED WORLD",10,muted,FW_SEMIBOLD);
    char info[100]; std::snprintf(info,sizeof(info),"TURN %d     %s     %.3f ms",app->turns,app->parallel?"OPENMP":"SEQUENTIAL",app->inference_ms);
    text(dc,550,24,info,12,RGB(186,207,213),FW_SEMIBOLD);
    rounded(dc,board_x-5,board_y-5,board_x+board_size+5,board_y+board_size+5,12,RGB(21,39,47),RGB(64,92,99));
    for(int yy=0;yy<40;++yy)for(int xx=0;xx<40;++xx){
        int x=board_x+xx*cell_size,y=board_y+yy*cell_size;
        rectangle(dc,x,y,x+cell_size,y+cell_size,(xx+yy)%2?RGB(20,39,45):RGB(23,44,49));
    }
    if(app->game.food){Cell p=*app->game.food;int x=board_x+p.first*cell_size+cell_size/2,y=board_y+(39-p.second)*cell_size+cell_size/2;
        disc(dc,x,y,6,RGB(121,90,38),RGB(121,90,38));disc(dc,x,y,4,RGB(255,211,103),RGB(255,237,183));}
    for(int i=0;i<4;++i){const auto& body=app->game.snakes[i].body;for(size_t j=body.size();j>0;--j){
        COLORREF c=j==1?mix(snake_colors[i],RGB(255,255,255),0.22f):snake_colors[i];draw_cell(dc,body[j-1],c,j==1);}}
    text(dc,board_x,625,app->game.over?"GAME OVER":"ARENA  /  40 x 40",12,pale,FW_BOLD);
    text(dc,board_x,646,"Food is shared. Each snake makes its own decision.",12,muted);
    text(dc,board_x,669,"SPACE  Pause / resume      R  New game",11,RGB(98,131,142));
    text(dc,panel_x,79,"AGENTS",12,muted,FW_BOLD);
    for(int i=0;i<4;++i){int x=panel_x+(i%4)*124,y=102;const auto& snake=app->game.snakes[i];
        rounded(dc,x,y,x+116,y+69,12,RGB(19,31,44),i==app->selected?snake_colors[i]:RGB(42,60,74));
        disc(dc,x+15,y+18,4,snake_colors[i],snake_colors[i]);
        text(dc,x+26,y+9,"SNAKE "+std::to_string(i),11,pale,FW_BOLD);
        text(dc,x+10,y+32,std::to_string(snake.score),20,snake_colors[i],FW_BOLD);
        text(dc,x+39,y+39,snake.alive?"ALIVE":"DEAD",10,snake.alive?RGB(137,207,172):RGB(159,118,126),FW_BOLD);
    }
    network_panel(dc);
    text(dc,panel_x,548,"CONTROLS",11,muted,FW_BOLD);
    text(dc,panel_x+180,663,std::string("ONLINE LEARNING: ")+(app->learning?"ON  /  EXPERIMENTAL":"OFF  /  BASELINE"),11,app->learning?RGB(109,222,176):muted,FW_BOLD);
}

void advance() {
    if (app->paused || app->game.over) return;
    std::array<Features, 4> features{};
    std::array<int, 4> actions{};
    for (int i = 0; i < 4; ++i) if (app->game.snakes[i].alive) features[i] = encode(app->game.observation(i));
    auto start = std::chrono::steady_clock::now();
#ifdef _OPENMP
#pragma omp parallel for if(app->parallel) num_threads(4) schedule(static)
#endif
    for (int i = 0; i < 4; ++i) if (app->game.snakes[i].alive) {
        app->traces[i] = app->models.models[i].trace(features[i]);
        app->trace_valid[i] = true;
    }
    std::array<float, 4> chosen_q{};
    for (int i = 0; i < 4; ++i) if (app->game.snakes[i].alive) {
        const auto& q = app->traces[i].q;
        actions[i] = app->learning ? app->learner.action(i, q, app->game.snakes[i].direction, app->models.reverse)
                                   : choose_action(q, app->game.snakes[i].direction, app->models.reverse);
        app->chosen[i] = actions[i];
        chosen_q[i] = app->learning ? app->learner.values(i, q)[actions[i]] : q[actions[i]];
    }
    app->inference_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    const auto before = app->game.snakes;
    const auto food = app->game.food;
    app->game.step(actions);
    if (app->learning) {
        for (int i = 0; i < 4; ++i) if (before[i].alive) {
            const auto& after = app->game.snakes[i];
            bool terminal = !after.alive || app->game.over;
            float reward = -0.01f;
            if (!after.alive) reward = -10.0f;
            else if (after.score > before[i].score) reward = 10.0f;
            else if (food) {
                auto distance = [&](Cell p) { return std::abs(p.first - food->first) + std::abs(p.second - food->second); };
                reward += 0.05f * (distance(before[i].body[0]) - distance(after.body[0]));
            }
            float next_best = 0.0f;
            if (!terminal) {
                auto next = app->learner.values(i, app->models.models[i].forward(encode(app->game.observation(i))));
                next_best = next[choose_action(next, after.direction, app->models.reverse)];
            }
            app->learner.update(i, actions[i], chosen_q[i], reward, next_best, terminal);
        }
        if ((app->turns + 1) % 25 == 0 || app->game.over) app->learner.save(app->learning_path);
    }
    ++app->turns;
}
void pause_toggle() {
    app->paused = !app->paused;
    SetWindowTextA(app->pause_button, app->paused ? "Resume" : "Pause");
}
void restart() { app->seed = std::random_device{}(); app->game.reset(app->seed); app->turns = 0; app->inference_ms = 0; app->trace_valid.fill(false); app->paused = false; SetWindowTextA(app->pause_button, "Pause"); }
void timer(HWND window) { SetTimer(window, timer_id, static_cast<UINT>(app->delay_ms), nullptr); }
LRESULT CALLBACK window_proc(HWND window, UINT message, WPARAM wparam, LPARAM lparam) {
    try {
        switch (message) {
        case WM_CREATE: {
            auto button = [&](const char* title, int id, int col, int row) {
                return CreateWindowA("BUTTON", title, WS_CHILD | WS_VISIBLE | BS_OWNERDRAW,
                    panel_x + col * 168, 566 + row * 43, 160, 34, window,
                    reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)), nullptr, nullptr);
            };
            app->pause_button = button("Pause", id_pause, 0, 0);
            button("New game", id_restart, 1, 0);
            button("Next snake", id_snake, 2, 0);
            button("Slower", id_slower, 0, 1);
            button("Faster", id_faster, 1, 1);
#ifdef _OPENMP
            app->mode_button = button("OpenMP: OFF", id_mode, 2, 1);
#endif
            app->learn_button = button("Learning: OFF", id_learn, 0, 2);
            timer(window); return 0;
        }
        case WM_COMMAND:
            switch (LOWORD(wparam)) {
            case id_pause: pause_toggle(); break;
            case id_snake: app->selected = (app->selected + 1) % 4; break;
            case id_learn:
                if (!app->learning_loaded) { app->learner.load(app->learning_path); app->learning_loaded = true; }
                if (app->learning) app->learner.save(app->learning_path);
                app->learning = !app->learning;
                SetWindowTextA(app->learn_button, app->learning ? "Learning: ON" : "Learning: OFF"); break;
            case id_restart: restart(); break;
            case id_slower: app->delay_ms = std::min(1000, app->delay_ms + 40); timer(window); break;
            case id_faster: app->delay_ms = std::max(20, app->delay_ms - 40); timer(window); break;
#ifdef _OPENMP
            case id_mode: app->parallel = !app->parallel; SetWindowTextA(app->mode_button, app->parallel ? "OpenMP: ON" : "OpenMP: OFF"); break;
#endif
            }
            InvalidateRect(window, nullptr, FALSE); return 0;
        case WM_DRAWITEM: {
            const auto* item = reinterpret_cast<DRAWITEMSTRUCT*>(lparam);
            if (item->CtlType != ODT_BUTTON) break;
            char caption[100]{}; GetWindowTextA(item->hwndItem, caption, 100);
            bool active = (item->CtlID == id_learn && app->learning) || (item->CtlID == id_mode && app->parallel);
            COLORREF bg = active ? RGB(32, 101, 84) : (item->itemState & ODS_SELECTED ? RGB(50, 74, 88) : RGB(30, 47, 60));
            rounded(item->hDC, 0, 0, item->rcItem.right, item->rcItem.bottom, 9, bg, active ? RGB(83, 195, 151) : RGB(60, 83, 94));
            HFONT font=CreateFontA(-12,0,0,0,FW_SEMIBOLD,FALSE,FALSE,FALSE,DEFAULT_CHARSET,OUT_DEFAULT_PRECIS,CLIP_DEFAULT_PRECIS,CLEARTYPE_QUALITY,DEFAULT_PITCH | FF_SWISS,"Segoe UI");
            HGDIOBJ old=SelectObject(item->hDC,font); SetBkMode(item->hDC,TRANSPARENT); SetTextColor(item->hDC,RGB(225,239,240));
            RECT rc=item->rcItem; DrawTextA(item->hDC,caption,-1,&rc,DT_CENTER|DT_VCENTER|DT_SINGLELINE);
            SelectObject(item->hDC,old); DeleteObject(font); return TRUE;
        }
        case WM_KEYDOWN:
            if (wparam == VK_SPACE) pause_toggle();
            if (wparam == 'R') restart();
            InvalidateRect(window, nullptr, FALSE); return 0;
        case WM_TIMER:
            if (wparam == timer_id) { advance(); InvalidateRect(window, nullptr, FALSE); }
            return 0;
        case WM_PAINT: {
            PAINTSTRUCT ps{}; HDC dc = BeginPaint(window, &ps);
            RECT client{}; GetClientRect(window, &client);
            HDC buffer = CreateCompatibleDC(dc);
            HBITMAP bitmap = CreateCompatibleBitmap(dc, client.right, client.bottom);
            HGDIOBJ old = SelectObject(buffer, bitmap);
            // WindowFromDC does not identify a memory DC; paint background explicitly.
            FillRect(buffer, &client, reinterpret_cast<HBRUSH>(GetStockObject(BLACK_BRUSH)));
            draw(buffer);
            BitBlt(dc, 0, 0, client.right, client.bottom, buffer, 0, 0, SRCCOPY);
            SelectObject(buffer, old); DeleteObject(bitmap); DeleteDC(buffer); EndPaint(window, &ps); return 0;
        }
        case WM_DESTROY: KillTimer(window, timer_id); if (app->learning) app->learner.save(app->learning_path); PostQuitMessage(0); return 0;
        }
    } catch (const std::exception& e) {
        MessageBoxA(window, e.what(), "Neuro Snake error", MB_OK | MB_ICONERROR);
        DestroyWindow(window); return 0;
    }
    return DefWindowProcA(window, message, wparam, lparam);
}
}
int WINAPI WinMain(HINSTANCE instance, HINSTANCE, LPSTR command_line, int show) {
    try {
        // The default model directory is relative to the project directory.
        std::string path = command_line && *command_line ? command_line : "snake_cpp_models";
        const auto last = path.find_last_not_of(" \t\r\n");
        if (last != std::string::npos) path.erase(last + 1);
        if (path.size() >= 2 && path.front() == '"' && path.back() == '"') path = path.substr(1, path.size() - 2);
        app = std::make_unique<App>(path);
        WNDCLASSA wc{}; wc.lpfnWndProc = window_proc; wc.hInstance = instance; wc.lpszClassName = "NeuroSnakeWindow"; wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
        if (!RegisterClassA(&wc)) throw std::runtime_error("Could not register window class");
        RECT bounds{0, 0, client_w, client_h};
        DWORD style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
        AdjustWindowRect(&bounds, style, FALSE);
        HWND window = CreateWindowA(wc.lpszClassName, "Neuro Snake", style, CW_USEDEFAULT, CW_USEDEFAULT, bounds.right - bounds.left, bounds.bottom - bounds.top, nullptr, nullptr, instance, nullptr);
        if (!window) throw std::runtime_error("Could not create window");
        ShowWindow(window, show); UpdateWindow(window);
        MSG message{}; while (GetMessage(&message, nullptr, 0, 0) > 0) { TranslateMessage(&message); DispatchMessage(&message); }
        return static_cast<int>(message.wParam);
    } catch (const std::exception& e) { MessageBoxA(nullptr, e.what(), "Neuro Snake error", MB_OK | MB_ICONERROR); return 1; }
}
