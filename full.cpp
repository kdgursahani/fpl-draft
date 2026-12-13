#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace std;

// C++ port of the uploaded Python fantasy-draft solver.
// CSV columns: player,position,expected_points
static const array<string,4> POS = {"GKP", "DEF", "MID", "FWD"};
static const array<int,4> QUOTA = {2,5,5,3};
static constexpr int DEFAULT_TEAMS = 4;
static constexpr double SCARCITY_WEIGHT = 1.0;
static constexpr double EPS = 1e-12;
static constexpr double NEG_INF = -numeric_limits<double>::infinity();

struct Player { int id{}; string name, pos; double points{}; };
int posIndex(string p) {
    transform(p.begin(), p.end(), p.begin(), [](unsigned char c){ return (char)toupper(c); });
    if (p == "GK") p = "GKP";
    for (int i=0;i<4;i++) if (POS[i] == p) return i;
    throw runtime_error("Invalid position: " + p);
}
vector<Player> loadPlayers(const string& path) {
    ifstream in(path); if (!in) throw runtime_error("Cannot open CSV: " + path);
    string line; if (!getline(in,line)) throw runtime_error("Empty CSV: " + path);
    // Simple CSV parser supporting quoted fields.
    auto splitCSV=[](const string& s){ vector<string> out; string x; bool q=false;
        for(size_t i=0;i<s.size();++i){ char c=s[i]; if(c=='"'){ if(q && i+1<s.size() && s[i+1]=='"'){x+='"';++i;} else q=!q; }
            else if(c==','&&!q){out.push_back(x);x.clear();} else x+=c; } out.push_back(x); return out; };
    auto headers=splitCSV(line); unordered_map<string,int> col;
    for(int i=0;i<(int)headers.size();++i){ if(i==0 && headers[i].size()>=3 && (unsigned char)headers[i][0]==0xEF && (unsigned char)headers[i][1]==0xBB && (unsigned char)headers[i][2]==0xBF) headers[i].erase(0,3); while(!headers[i].empty() && isspace((unsigned char)headers[i].back())) headers[i].pop_back(); while(!headers[i].empty() && isspace((unsigned char)headers[i].front())) headers[i].erase(headers[i].begin()); col[headers[i]]=i; }
    for(auto key:{"player","position","expected_points"}) if(!col.count(key)) throw runtime_error(string("CSV missing column: ")+key);
    vector<Player> ps; int id=0;
    while(getline(in,line)){ if(line.empty()) continue; auto r=splitCSV(line); auto get=[&](string k)->string {int j=col[k]; string v=j<(int)r.size()?r[j]:""; while(!v.empty() && isspace((unsigned char)v.back())) v.pop_back(); while(!v.empty() && isspace((unsigned char)v.front())) v.erase(v.begin()); return v;};
        Player p; p.id=id++; p.name=get("player"); p.pos=get("position"); p.points=stod(get("expected_points"));
        while(!p.name.empty() && isspace((unsigned char)p.name.front())) p.name.erase(p.name.begin());
        while(!p.name.empty() && isspace((unsigned char)p.name.back())) p.name.pop_back();
        p.pos=POS[posIndex(p.pos)]; ps.push_back(p);
    } return ps;
}
vector<int> snakeOrder(int n,int rounds){ vector<int> o; for(int r=0;r<rounds;r++) if(r%2==0) for(int t=0;t<n;t++)o.push_back(t); else for(int t=n-1;t>=0;t--)o.push_back(t); return o; }
struct Roster { vector<Player> players; array<int,4> count{}; };
using Rosters=vector<Roster>;
void addPlayer(Roster& r,const Player& p){r.players.push_back(p);r.count[posIndex(p.pos)]++;}
bool canDraft(const Roster& r,const Player& p){return r.count[posIndex(p.pos)]<QUOTA[posIndex(p.pos)];}
bool complete(const Roster& r){for(int p=0;p<4;p++)if(r.count[p]<QUOTA[p])return false;return true;}

struct Metrics {
    double mean=0, median=0, sd=0, cv=0, minimum=0, maximum=0, range=0;
    array<double,4> posSD{}; vector<double> scores; vector<int> ranks;
};
Metrics analyze(const Rosters& rs,const string& label,bool report=true){
    if(rs.empty()) throw runtime_error("No rosters to analyze");
    Metrics m; array<vector<double>,4> bypos; int deficits=0;
    for(auto& r:rs){ double s=0; for(auto& p:r.players){s+=p.points;bypos[posIndex(p.pos)].push_back(p.points);} m.scores.push_back(s); for(int p=0;p<4;p++) deficits+=max(0,QUOTA[p]-r.count[p]); }
    m.mean=accumulate(m.scores.begin(),m.scores.end(),0.0)/m.scores.size();
    auto sorted=m.scores; sort(sorted.begin(),sorted.end()); int n=sorted.size(); m.median=n%2?sorted[n/2]:(sorted[n/2-1]+sorted[n/2])/2;
    double var=0; for(double x:m.scores)var+=(x-m.mean)*(x-m.mean); m.sd=sqrt(var/n); m.cv=m.mean==0?0:m.sd/abs(m.mean);
    m.minimum=sorted.front();m.maximum=sorted.back();m.range=m.maximum-m.minimum;
    for(int p=0;p<4;p++){ vector<double> v(rs.size(),0); for(int t=0;t<(int)rs.size();t++)for(auto& x:rs[t].players)if(posIndex(x.pos)==p)v[t]+=x.points; double mu=accumulate(v.begin(),v.end(),0.0)/v.size(),vv=0;for(double x:v)vv+=(x-mu)*(x-mu);m.posSD[p]=sqrt(vv/v.size()); }
    vector<pair<double,int>> ord; for(int i=0;i<n;i++)ord.push_back({m.scores[i],i}); sort(ord.begin(),ord.end(),greater<>());m.ranks.resize(n);for(int i=0;i<n;i++)m.ranks[ord[i].second]=i+1;
    if(report){cout<<"\n"<<label<<" DRAFT ANALYSIS\n"<<string(65,'=')<<"\n"<<fixed<<setprecision(2)
        <<"Mean team score:      "<<m.mean<<"\nMedian team score:    "<<m.median<<"\nStd. deviation:       "<<m.sd<<"\nCoefficient of var.: "<<setprecision(2)<<m.cv*100<<"%\nMinimum team score:   "<<m.minimum<<"\nScore range:          "<<m.range<<"\nPositional std. deviation:\n";
        for(int p=0;p<4;p++)cout<<"  "<<POS[p]<<": "<<m.posSD[p]<<"\n";
        cout<<"Roster deficit:       "<<deficits<<" missing slots\n\nTeam ranks:\n";for(int i=0;i<n;i++)cout<<"  Team "<<i+1<<": overall #"<<m.ranks[i]<<", "<<m.scores[i]<<" points\n";
    }return m;
}
void validateSupply(const vector<Player>& ps,int n){array<int,4> c{};for(auto&p:ps)c[posIndex(p.pos)]++;for(int i=0;i<4;i++)if(c[i]<n*QUOTA[i])throw runtime_error(POS[i]+" requires "+to_string(n*QUOTA[i])+" players, only "+to_string(c[i])+" available");}

// GREEDY --------------------------------------------------------------------
Rosters runGreedy(const vector<Player>& ps,int n,bool verbose=false){validateSupply(ps,n);array<vector<Player>,4> pool;for(auto&p:ps)pool[posIndex(p.pos)].push_back(p);for(auto&v:pool)sort(v.begin(),v.end(),[](auto&a,auto&b){return a.points>b.points;});
    array<int,4> next{};Rosters rs(n);auto order=snakeOrder(n,15);for(int turn=0;turn<(int)order.size();turn++){int t=order[turn],bp=-1;double best=NEG_INF;for(int p=0;p<4;p++)if(rs[t].count[p]<QUOTA[p]&&next[p]<(int)pool[p].size()&&pool[p][next[p]].points>best){best=pool[p][next[p]].points;bp=p;}if(bp<0)throw runtime_error("No legal greedy pick");Player x=pool[bp][next[bp]++];addPlayer(rs[t],x);if(verbose)cout<<"Pick "<<turn+1<<" | Team "<<t+1<<" | "<<POS[bp]<<" | "<<x.name<<" | "<<x.points<<"\n";}return rs;}

// EXACT POSITIONAL DP (memoized, packed keys, flat hash table) --------------
struct ExactDP {
    static constexpr int MAXN = 7;                 // 432^7 < 2^64
    static constexpr uint64_t EMPTY = ~0ull;
    int n, turns;
    vector<int> order;
    array<vector<double>,4> pool;
    array<uint64_t,4> W{1,3,18,108};               // per-position weight inside a team digit
    array<uint64_t,MAXN> mul{};                    // 432^team
    vector<array<int,4>> c;                        // live roster counts per team
    array<int,4> used{};                           // live drafted count per position

    // open-addressing table: keys[slot], vals[slot*n .. slot*n+n)
    vector<uint64_t> keys; vector<double> vals; size_t cap, cnt = 0;

    static uint64_t mix(uint64_t x){
        x += 0x9e3779b97f4a7c15ull;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
        return x ^ (x >> 31);
    }
    size_t findSlot(uint64_t key) const {
        size_t i = mix(key) & (cap - 1);
        while (keys[i] != EMPTY && keys[i] != key) i = (i + 1) & (cap - 1);
        return i;
    }
    void grow(){
        vector<uint64_t> ok = move(keys); vector<double> ov = move(vals);
        size_t oc = cap; cap *= 2;
        keys.assign(cap, EMPTY); vals.assign(cap * n, 0.0);
        for (size_t i = 0; i < oc; i++) if (ok[i] != EMPTY) {
            size_t s = findSlot(ok[i]);
            keys[s] = ok[i];
            copy(ov.begin() + i * n, ov.begin() + (i + 1) * n, vals.begin() + s * n);
        }
    }

    ExactDP(const vector<Player>& ps, int teams) : n(teams), turns(teams * 15), order(snakeOrder(teams, 15)) {
        if (n > MAXN) throw runtime_error("Exact DP supports at most 7 teams");
        validateSupply(ps, n);
        for (auto& x : ps) pool[posIndex(x.pos)].push_back(x.points);
        for (auto& v : pool) sort(v.begin(), v.end(), greater<double>());
        mul[0] = 1; for (int t = 1; t < MAXN; t++) mul[t] = mul[t-1] * 432ull;
        c.assign(n, array<int,4>{0,0,0,0});
        cap = 1ull << 20; keys.assign(cap, EMPTY); vals.assign(cap * n, 0.0);
    }

    bool legal(int team, int p) const { return c[team][p] < QUOTA[p] && used[p] < (int)pool[p].size(); }

    // Fills out[0..n) with each team's optimal future points from this state.
    void solve(int turn, uint64_t key, double* out) {
        if (turn == turns) { for (int i = 0; i < n; i++) out[i] = 0; return; }
        size_t s = findSlot(key);
        if (keys[s] == key) { copy(vals.begin() + s * n, vals.begin() + (s + 1) * n, out); return; }

        int team = order[turn];
        double best[MAXN], tmp[MAXN];
        double bestTeam = NEG_INF; bool have = false;
        for (int p = 0; p < 4; p++) {
            if (!legal(team, p)) continue;
            double gain = pool[p][used[p]];
            c[team][p]++; used[p]++;
            solve(turn + 1, key + W[p] * mul[team], tmp);   // may rehash; tmp is copied out already
            c[team][p]--; used[p]--;
            tmp[team] += gain;
            if (tmp[team] > bestTeam + EPS) {
                bestTeam = tmp[team]; have = true;
                for (int i = 0; i < n; i++) best[i] = tmp[i];
            }
        }
        if (!have) throw runtime_error("Exact DP found no action");

        if ((cnt + 1) * 2 > cap) grow();
        s = findSlot(key);                                   // recompute: table may have grown
        keys[s] = key; cnt++;
        for (int i = 0; i < n; i++) vals[s * n + i] = best[i];
        for (int i = 0; i < n; i++) out[i] = best[i];
    }

    vector<tuple<int,int,double,int>> simulate() {
        double root[MAXN];
        solve(0, 0, root);

        // Reconstruct the optimal line from the memo table.
        for (auto& a : c) a = {0,0,0,0};
        used = {0,0,0,0};
        uint64_t key = 0;
        vector<tuple<int,int,double,int>> picks;
        for (int turn = 0; turn < turns; turn++) {
            int team = order[turn];
            int bp = -1; double bv = NEG_INF; double tmp[MAXN];
            for (int p = 0; p < 4; p++) {
                if (!legal(team, p)) continue;
                c[team][p]++; used[p]++;
                solve(turn + 1, key + W[p] * mul[team], tmp);
                c[team][p]--; used[p]--;
                double value = tmp[team] + pool[p][used[p]];
                if (value > bv + EPS) { bv = value; bp = p; }
            }
            if (bp < 0) throw runtime_error("Exact DP found no action");
            int bidx = used[bp];
            picks.emplace_back(team, bp, pool[bp][bidx], bidx);
            c[team][bp]++; used[bp]++;
            key += W[bp] * mul[team];
        }
        return picks;
    }
};
Rosters runExact(const vector<Player>&ps,int n,bool verbose=false){ExactDP solver(ps,n);auto picks=solver.simulate();array<vector<Player>,4> pool;for(auto&p:ps)pool[posIndex(p.pos)].push_back(p);for(auto&v:pool)sort(v.begin(),v.end(),[](auto&a,auto&b){return a.points>b.points;});Rosters rs(n);int k=0;for(auto [t,p,pts,j]:picks){Player x=pool[p][j];addPlayer(rs[t],x);if(verbose)cout<<"Pick "<<++k<<" | Team "<<t+1<<" | "<<POS[p]<<" | "<<x.name<<" | "<<pts<<"\n";}return rs;}

// LIMITED LOOKAHEAD ---------------------------------------------------------
// Dynamic bitset permits player pools larger than 64 entries. The memo key
// serializes the remaining-player mask and roster counts.
struct Lookahead {
    int n, depth=6, topK=1, total; vector<int> order; vector<Player> players; vector<vector<int>> bypos; vector<uint64_t> initialMask; 
    struct Result { vector<double> score; };
    unordered_map<string,vector<double>> memo;
    Lookahead(const vector<Player>&ps,int teams):n(teams),total(teams*15),order(snakeOrder(teams,15)),players(ps),bypos(4){validateSupply(ps,n);for(int i=0;i<(int)ps.size();i++)bypos[posIndex(ps[i].pos)].push_back(i);for(auto&v:bypos)sort(v.begin(),v.end(),[&](int a,int b){return players[a].points>players[b].points;});initialMask.assign((ps.size()+63)/64,~0ull);if(ps.size()%64)initialMask.back()=(1ull<<(ps.size()%64))-1;}
    bool has(const vector<uint64_t>&m,int i)const{return (m[i/64]>>(i%64))&1ull;}
    vector<int> candidates(const vector<uint64_t>&mask,const vector<int>&counts,int team){vector<int> c;for(int p=0;p<4;p++){if(counts[team*4+p]>=QUOTA[p])continue;int found=0;for(int i:bypos[p])if(has(mask,i)){c.push_back(i);if(++found>=topK)break;}}return c;}
    void apply(vector<uint64_t>&m,vector<int>&c,int team,int idx){m[idx/64]&=~(1ull<<(idx%64));c[team*4+posIndex(players[idx].pos)]++;}
    string key(int idx,const vector<uint64_t>&m,const vector<int>&c,int d){string s; s.reserve(24+m.size()*8+c.size()*2);s.append((char*)&idx,sizeof(idx));s.append((char*)&d,sizeof(d));for(auto x:m)s.append((char*)&x,sizeof(x));for(int x:c)s.append((char*)&x,sizeof(x));return s;}
    vector<double> greedyCompletion(int idx,vector<uint64_t> mask,vector<int> counts){vector<double> out(n,0);for(int j=idx;j<total;j++){int t=order[j];auto cand=candidates(mask,counts,t);if(cand.empty())throw runtime_error("No legal lookahead candidate");int best=*max_element(cand.begin(),cand.end(),[&](int a,int b){return players[a].points<players[b].points;});apply(mask,counts,t,best);out[t]+=players[best].points;}return out;}
    vector<double> solve(int idx,const vector<uint64_t>&mask,const vector<int>&counts,int d){if(idx==total)return vector<double>(n,0);if(d==0)return greedyCompletion(idx,mask,counts);string k=key(idx,mask,counts,d);auto it=memo.find(k);if(it!=memo.end())return it->second;int t=order[idx];auto cand=candidates(mask,counts,t);if(cand.empty())throw runtime_error("No legal lookahead candidate");vector<double> best;double bestVal=NEG_INF;for(int x:cand){auto m=mask;auto c=counts;apply(m,c,t,x);auto v=solve(idx+1,m,c,d-1);v[t]+=players[x].points;if(v[t]>bestVal){bestVal=v[t];best=move(v);}}memo.emplace(move(k),best);return best;}
    int choose(int idx,const vector<uint64_t>&mask,const vector<int>&counts){memo.clear();int t=order[idx],d=min(depth,total-idx);auto cand=candidates(mask,counts,t);int best=-1;double bv=NEG_INF;for(int x:cand){auto m=mask;auto c=counts;apply(m,c,t,x);auto v=solve(idx+1,m,c,d-1);double value=players[x].points+v[t];if(value>bv){bv=value;best=x;}}return best;}
    Rosters run(bool verbose=false){auto mask=initialMask;vector<int> counts(n*4,0);Rosters rs(n);for(int idx=0;idx<total;idx++){int t=order[idx],x=choose(idx,mask,counts);if(x<0)throw runtime_error("Lookahead no pick");if(verbose)cout<<"Pick "<<idx+1<<" | Team "<<t+1<<" | "<<players[x].pos<<" | "<<players[x].name<<" | "<<players[x].points<<"\n";apply(mask,counts,t,x);addPlayer(rs[t],players[x]);}return rs;}
};

// SUPPLY-DEMAND HEURISTIC ---------------------------------------------------
int teamAtPick(int pick,int n){int r=(pick-1)/n,k=(pick-1)%n;return r%2==0?k:n-1-k;}
int nextPick(int current,int team,int n){for(int p=current+1;p<=n*15;p++)if(teamAtPick(p,n)==team)return p;return -1;}
array<int,4> remainingDemand(const Rosters&rs){array<int,4>d{};for(auto&r:rs)for(int p=0;p<4;p++)d[p]+=max(0,QUOTA[p]-r.count[p]);return d;}
array<double,4> scarcity(const Rosters&rs,const vector<Player>&pool){auto d=remainingDemand(rs);array<int,4>s{};for(auto&x:pool)s[posIndex(x.pos)]++;array<double,4> raw{};double mx=0;for(int p=0;p<4;p++){raw[p]=s[p]?double(d[p])/s[p]:0;mx=max(mx,raw[p]);}if(mx>0)for(double&x:raw)x/=mx;return raw;}
array<double,4> replacement(const Rosters&rs,const vector<Player>&pool){auto d=remainingDemand(rs);array<vector<double>,4>v;for(auto&x:pool)v[posIndex(x.pos)].push_back(x.points);array<double,4>r{};for(int p=0;p<4;p++){sort(v[p].begin(),v[p].end(),greater<double>());r[p]=d[p]<(int)v[p].size()?v[p][d[p]]:0;}return r;}
double sdScore(const Player&x,const array<double,4>&sc,const array<double,4>&rep){int p=posIndex(x.pos);return x.points+SCARCITY_WEIGHT*sc[p]*max(0.0,x.points-rep[p]);}
Player bestOpponentPick(const Roster&r,const Rosters&rs,const vector<Player>&pool){auto sc=scarcity(rs,pool);auto rep=replacement(rs,pool);int bi=-1;double bv=NEG_INF;for(int i=0;i<(int)pool.size();i++)if(canDraft(r,pool[i])){double v=sdScore(pool[i],sc,rep);if(v>bv){bv=v;bi=i;}}if(bi<0)throw runtime_error("No supply-demand opponent pick");return pool[bi];}
pair<vector<Player>,Rosters> forecast(int pick,int our,const Player&candidate,const vector<Player>&pool,const Rosters&rs,int n){auto fp=pool;auto fr=rs;auto it=find_if(fp.begin(),fp.end(),[&](auto&x){return x.id==candidate.id;});if(it==fp.end())throw runtime_error("Forecast candidate missing");fp.erase(it);addPlayer(fr[our],candidate);int nxt=nextPick(pick,our,n);if(nxt>=0)for(int f=pick+1;f<nxt;f++){int t=teamAtPick(f,n);if(t==our||complete(fr[t]))continue;Player x=bestOpponentPick(fr[t],fr,fp);auto z=find_if(fp.begin(),fp.end(),[&](auto&a){return a.id==x.id;});fp.erase(z);addPlayer(fr[t],x);}return {fp,fr};}
double completionValue(const Roster&r,const vector<Player>&pool,const Rosters*rs=nullptr,int our=-1){array<int,4> need{};for(int p=0;p<4;p++)need[p]=QUOTA[p]-r.count[p];array<vector<double>,4>v;for(auto&x:pool)v[posIndex(x.pos)].push_back(x.points);for(int p=0;p<4;p++){sort(v[p].begin(),v[p].end(),greater<double>());if((int)v[p].size()<need[p])return NEG_INF;}double total=0;for(int p=0;p<4;p++){int opp=0;if(rs&&our>=0)for(int t=0;t<(int)rs->size();t++)if(t!=our)opp+=max(0,QUOTA[p]-(*rs)[t].count[p]);for(int j=0;j<need[p];j++){int drained=(int)round((double(j)/need[p])*opp);int idx=min(j+drained,(int)v[p].size()-(need[p]-j));total+=v[p][idx];}}return total;}
double evaluateCandidate(int pick,int team,const Player&x,const vector<Player>&pool,const Rosters&rs,int n){auto [fp,fr]=forecast(pick,team,x,pool,rs,n);double c=completionValue(fr[team],fp,&fr,team);return c==NEG_INF?NEG_INF:x.points+c;}
struct SupplyResult{Rosters rosters;};
Rosters runSupply(const vector<Player>&ps,int n,const unordered_set<int>&smart,bool verbose=false){validateSupply(ps,n);vector<Player>pool=ps;sort(pool.begin(),pool.end(),[](auto&a,auto&b){return a.points>b.points;});Rosters rs(n);for(int pick=1;pick<=n*15;pick++){int t=teamAtPick(pick,n);if(complete(rs[t]))continue;Player best;bool found=false;double bv=NEG_INF;if(smart.count(t)){array<int,4>seen;seen.fill(0);vector<Player>cand;for(auto&x:pool)if(canDraft(rs[t],x)&&!seen[posIndex(x.pos)]){cand.push_back(x);seen[posIndex(x.pos)]=1;}for(auto&x:cand){double v=evaluateCandidate(pick,t,x,pool,rs,n);if(v>bv){bv=v;best=x;found=true;}}}else{for(auto&x:pool)if(canDraft(rs[t],x)){best=x;found=true;break;}}if(!found)throw runtime_error("No valid supply-demand pick for team "+to_string(t+1));auto it=find_if(pool.begin(),pool.end(),[&](auto&x){return x.id==best.id;});pool.erase(it);addPlayer(rs[t],best);if(verbose)cout<<"Pick "<<pick<<" | Team "<<t+1<<" | "<<best.pos<<" | "<<best.name<<" | "<<best.points<<" | "<<(smart.count(t)?"smart":"greedy")<<"\n";}return rs;}

void printComparison(const vector<pair<string,Metrics>>& results){cout<<"\nFULL MODE - ALGORITHM SUMMARY\n";cout<<left<<setw(20)<<"Algorithm"<<right<<setw(10)<<"Mean"<<setw(10)<<"Median"<<setw(10)<<"SD"<<setw(10)<<"Min"<<setw(10)<<"Range"<<"\n";for(auto&[name,m]:results)cout<<left<<setw(20)<<name<<right<<fixed<<setprecision(2)<<setw(10)<<m.mean<<setw(10)<<m.median<<setw(10)<<m.sd<<setw(10)<<m.minimum<<setw(10)<<m.range<<"\n";}

int main(int argc,char**argv){try{
    string mode,csv="draft_data.csv",greedyCsv="draft_data_greedy.csv";bool csvOverride=false;int n=DEFAULT_TEAMS;bool verbose=true;
    for(int i=1;i<argc;i++){string a=argv[i];auto need=[&](){if(i+1>=argc)throw runtime_error("Missing value for "+a);return string(argv[++i]);};if(a=="--mode")mode=need();else if(a=="--csv_path"||a=="--csv-path"){csv=need();greedyCsv=csv;csvOverride=true;}else if(a=="--greedy_csv_path"||a=="--greedy-csv-path")greedyCsv=need();else if(a=="--num_teams"||a=="--num-teams")n=stoi(need());else if(a=="--quiet")verbose=false;else if(a=="--help"){cout<<"Usage: ./fantasy_draft --mode greedy|lookahead|supply-demand|supply-compare|exact_dp|full [--csv_path FILE] [--greedy_csv_path FILE] [--num_teams N] [--quiet]\n";return 0;}else throw runtime_error("Unknown argument: "+a);}
    if(mode.empty()) throw runtime_error("Specify --mode");
    if(n<1) throw runtime_error("num_teams must be positive");
    if(mode=="full"&&n>5) throw runtime_error("full mode supports at most 5 teams (Exact DP state space)");
    auto ps=loadPlayers(csv);if(mode=="greedy"){auto greedyPlayers=csvOverride?ps:loadPlayers(greedyCsv);auto r=runGreedy(greedyPlayers,n,verbose);analyze(r,"Greedy");}
    else if(mode=="exact_dp"){auto r=runExact(ps,n,verbose);analyze(r,"Exact DP");}
    else if(mode=="lookahead"){Lookahead s(ps,n);auto r=s.run(verbose);analyze(r,"Limited lookahead");}
    else if(mode=="supply-demand"){unordered_set<int> all;for(int i=0;i<n;i++)all.insert(i);auto r=runSupply(ps,n,all,verbose);analyze(r,"Supply-demand");}
    else if(mode=="supply-compare"){unordered_set<int> none;auto base=runSupply(ps,n,none,false);vector<double> gains;cout<<"\nSUPPLY-DEMAND VS GREEDY (one smart team, rest greedy)\n"<<left<<setw(8)<<"Slot"<<setw(15)<<"All-greedy"<<setw(15)<<"One-smart"<<setw(12)<<"Gain"<<"\n";for(int slot=0;slot<n;slot++){unordered_set<int> one{slot};auto r=runSupply(ps,n,one,false);double b=0,x=0;for(auto&p:base[slot].players)b+=p.points;for(auto&p:r[slot].players)x+=p.points;gains.push_back(x-b);cout<<left<<setw(8)<<slot+1<<setw(15)<<fixed<<setprecision(2)<<b<<setw(15)<<x<<setw(12)<<showpos<<x-b<<noshowpos<<"\n";}cout<<"Mean gain over greedy: "<<accumulate(gains.begin(),gains.end(),0.0)/gains.size()<<"\n";}
    else if(mode=="full"){vector<pair<string,Metrics>> res;cerr<<"Running Greedy...\n";auto greedyPlayers=csvOverride?ps:loadPlayers(greedyCsv);res.push_back({"Greedy",analyze(runGreedy(greedyPlayers,n,false),"Greedy",false)});cerr<<"Running Limited lookahead...\n";Lookahead l(ps,n);res.push_back({"Limited lookahead",analyze(l.run(false),"Limited lookahead",false)});cerr<<"Running Supply-demand...\n";unordered_set<int> all;for(int i=0;i<n;i++)all.insert(i);res.push_back({"Supply-demand",analyze(runSupply(ps,n,all,false),"Supply-demand",false)});cerr<<"Running Exact DP...\n";res.push_back({"Exact DP",analyze(runExact(ps,n,false),"Exact DP",false)});printComparison(res);}
    else throw runtime_error("Unknown mode: "+mode);
}catch(const exception&e){cerr<<"Error: "<<e.what()<<"\n";return 1;}return 0;
}
