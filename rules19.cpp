// C ABI for the 19x19 trainer. Black is +1, white is -1.
#include <algorithm>
#include <cstdint>
#include <cstring>
namespace {
constexpr int N=19, P=N*N;
struct Grid {
    int around[P][4]{}, count[P]{};
    Grid(){
        for(int a=0;a<P;a++){
            if(a>=N) around[a][count[a]++]=a-N;
            if(a<P-N) around[a][count[a]++]=a+N;
            if(a%N) around[a][count[a]++]=a-1;
            if(a%N!=N-1) around[a][count[a]++]=a+1;
        }
    }
} grid;
#define NEIGHBOR(a,b) for(int k_##b=0,b; k_##b<grid.count[a] && ((b=grid.around[a][k_##b]),true); ++k_##b)
struct Board {
    int ply,ko,last,passes;
    int8_t cells[P];
    int turn() const {return ply%2?-1:1;}
};
struct Groups {
    int id[P]{},lib[P+1]{},stamp[P]{},size[P+1]{},queue[P];
    int group(const Board& b,int a){
        if(id[a]) return id[a];
        int g=a+1;
        id[a]=g;
        queue[0]=a;
        int n=1;
        for(int i=0;i<n;i++){
            NEIGHBOR(queue[i],j){
                if(b.cells[j]==b.cells[a]){
                    if(!id[j]){id[j]=g;queue[n++]=j;}
                }else if(!b.cells[j] && stamp[j]!=g){
                    stamp[j]=g;lib[g]++;
                }
            }
        }
        size[g]=n;
        return g;
    }
};
}
extern "C" {
// Input planes: own, enemy, last, ko, black, passed, legal, capture,
// friendly atari escape, likely eye, two or more immediate liberties.
void features(const Board& b,int8_t* x){
    std::memset(x,0,P*11);
    Groups groups;
    int us=b.turn();
    for(int a=0;a<P;a++){
        x[a]=b.cells[a]==us;
        x[P+a]=b.cells[a]==-us;
        x[2*P+a]=b.last==a;
        x[3*P+a]=b.ko==a;
        x[4*P+a]=us==1;
        x[5*P+a]=b.passes>0;
        if(b.cells[a]||b.ko==a) continue;
        bool connected=false,escape=false,capture=false,eye=true;
        int empty=0;
        NEIGHBOR(a,j){
            if(b.cells[j]!=us) eye=false;
            if(!b.cells[j]){empty++;continue;}
            int g=groups.group(b,j);
            if(b.cells[j]==us){
                connected|=groups.lib[g]>1;
                escape|=groups.lib[g]==1;
            }else capture|=groups.lib[g]==1;
        }
        if(eye){
            int bad=0;
            for(int dy:{-1,1}) for(int dx:{-1,1}){
                int y=a/N+dy, c=a%N+dx;
                if(y>=0&&y<N&&c>=0&&c<N) bad+=b.cells[y*N+c]==-us;
            }
            eye=bad<(grid.count[a]==4?2:1);
        }
        x[6*P+a]=empty||connected||capture;
        x[7*P+a]=capture;
        x[8*P+a]=escape;
        x[9*P+a]=eye;
        x[10*P+a]=empty>=2;
    }
}
// Internal transition: callers validate moves against plane 6 first.
void advance(Board& b,int a){
    int us=b.turn();
    b.ply++;b.ko=-1;b.last=a;
    if(a==P){b.passes++;return;}
    b.passes=0;
    b.cells[a]=us;
    Groups g;
    int taken=0,point=-1;
    NEIGHBOR(a,j){
        if(b.cells[j]!=-us||g.id[j]) continue;
        int id=g.group(b,j);
        if(g.lib[id]) continue;
        taken+=g.size[id];point=j;
        for(int i=0;i<g.size[id];i++) b.cells[g.queue[i]]=0;
    }
    if(taken==1){
        int self=g.group(b,a);
        if(g.size[self]==1&&g.lib[self]==1) b.ko=point;
    }
}
double area_score(const Board& b,int8_t* owner){
    if(owner) std::memcpy(owner,b.cells,P);
    double result=-7.5;
    bool seen[P]{};
    int q[P];
    for(int a=0;a<P;a++){
        if(b.cells[a]){result+=b.cells[a];continue;}
        if(seen[a]) continue;
        int n=1,colors=0;
        q[0]=a;seen[a]=true;
        for(int i=0;i<n;i++){
            NEIGHBOR(q[i],j){
                if(b.cells[j]) colors|=b.cells[j]>0?1:2;
                else if(!seen[j]){seen[j]=true;q[n++]=j;}
            }
        }
        int color=colors==1?1:colors==2?-1:0;
        if(owner) for(int k=0;k<n;k++) owner[q[k]]=color;
        result+=color*n;
    }
    return result;
}
double margin(const Board& b){return area_score(b,nullptr);}
}
