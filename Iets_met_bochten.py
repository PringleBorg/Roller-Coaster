import numpy as np
import matplotlib.pyplot as plt

g = 9.81

hoek_bocht = 180.0
hoogteverschil = 5.0
aanloop = 10
w0 = 15.0
h = 0.01
max_g = 5.0
stralen = np.linspace(3, 8, 6)
kantelingen = np.linspace(0, 1, 11)

def functie(p):
    p = np.clip(p,0,1)
    s = 10 * p**3 - 15 * p**4 + 6 * p**5
    ds = 30 * p**2 * (1 - p)**2
    dds = 60 * p * (1 - p) * (1 - 2 * p)
    return s, ds, dds

class Bocht:
    def __init__(self, straal, baan_kanteling):
        self.straal = straal
        self.baan_kanteling = baan_kanteling
        self.hoek = np.radians(hoek_bocht)
        self.lengte = 1.875 * abs(self.hoek) * straal
        self.begin = -aanloop
        self.eind = self.lengte + aanloop
        self.grid = np.linspace(self.begin, self.eind, 20001)
        self.positie_berekenen()
        
    def richting(self,lamb):
        s, ds, _ = functie(lamb / self.lengte)
        psi = self.hoek * s
        dpsi = self.hoek * ds / self.lengte
        return psi, dpsi

    def integreer(self, f):
        stukjes = (f[1:] + f[:-1]) / 2 * np.diff(self.grid)
        return np.concatenate(([0], np.cumsum(stukjes)))
    
    def positie_berekenen(self):
        psi = self.richting(self.grid)[0]
        self.x = self.integreer(np.cos(psi)) + self.begin
        self.z = self.integreer(np.sin(psi))
        
    def functions(self, lamb):
        lamb = np.asarray(lamb, dtype=float)
        psi, dpsi = self.richting(lamb)
        s, ds, dds = functie(lamb / self.lengte)
        H = hoogteverschil
        r = np.array([
            np.interp(lamb, self.grid, self.x),
            -H * s,
            np.interp(lamb, self.grid, self.z)])
        dr = np.array([
            np.cos(psi),
            -H * ds / self.lengte,
            np.sin(psi)])
        ddr = np.array([
            -np.sin(psi) * dpsi,
            -H * dds / self.lengte**2,
            np.cos(psi) * dpsi])
        return r, dr, ddr
    
    def rollercoaster_u(self, lamb, u):
        _, dr, ddr = self.functions(lamb)
        teller = (-g * dr[1] - np.sum(dr * ddr, axis=0) * u**2)
        noemer = np.sum(dr**2, axis=0)
        return teller / noemer
        
    def g_krachten(self, lamb, u):
        d, dr, ddr = self.functions(lamb)
        f = ddr * u**2 + dr * self.rollercoaster_u(lamb, u)
        f[1] += g
        T = dr / np.linalg.norm(dr, axis=0)
        loodrecht = -T * T[1]
        loodrecht[1] += 1
        loodrecht /= np.linalg.norm(loodrecht, axis=0)
        beta = self.kantelhoek(lamb)
        omhoog = (np.cos(beta) * loodrecht + np.sin(beta) * np.cross(T, loodrecht, axis=0))
        rechts = np.cross(T, omhoog, axis=0)
        g_verticaal = np.sum(f * omhoog, axis=0) / g
        g_horizontaal = np.sum(f * rechts, axis=0) / g
        return g_verticaal, g_horizontaal
    
    def kantelhoek(self, lamb):
        y = self.functions(lamb)[0][1]
        v2 = np.maximum(w0**2 -2 * g * y, 0)
        kromming = self.richting(lamb)[1]
        return self.baan_kanteling * np.arctan(v2 * kromming / g)
    
    def simuleer(self):
        t = 0
        lamb = self.begin
        u = w0
        tijden = []
        posities = []
        snelheden = []
        verticale_g = []
        horizontale_g = []
        while lamb < self.eind and t < 30:
            tijden.append(t)
            posities.append(lamb)
            snelheden.append(u)
            vg, hg = self.g_krachten(lamb, u)
            verticale_g.append(vg)
            horizontale_g.append(hg)
            versnelling = self.rollercoaster_u(lamb, u)
            lamb += h * u
            u += h * versnelling
            t += h
        return np.array(tijden), np.array(posities), np.array(snelheden), np.array(verticale_g), np.array(horizontale_g)
    
def resultaten_berekenen():
    resultaten = {}
    for straal in stralen:
        verticale_g = []
        zijwaartse_g = []
        for kanteling in kantelingen:
            test = Bocht(straal, kanteling)
            _, _, _, gv, gz = test.simuleer()
            verticale_g.append(np.max(np.abs(gv)))
            zijwaartse_g.append(np.max(np.abs(gz)))
        resultaten[straal] = (verticale_g, zijwaartse_g)
    return resultaten

def grafieken_maken(resultaten):
    #verticale g-krachten
    plt.figure(figsize=(9, 6))
    for straal in stralen:
        verticale_g, zijwaartse_g = resultaten[straal]
        plt.plot(kantelingen, verticale_g,
                 marker="o",
                 label=f"Straal {straal:.1f} m")
    plt.xlabel("Kantelfactor")
    plt.ylabel("Maximale verticale g-kracht")
    plt.title("Verticale g-kracht per bochtradius")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()
    #zijwaartse g-krachten
    plt.figure(figsize=(9, 6))
    for straal in stralen:
        verticale_g, zijwaartse_g = resultaten[straal]
        plt.plot(kantelingen, zijwaartse_g,
                 marker="o",
                 label=f"Straal {straal:.1f} m")
    plt.xlabel("Kantelfactor")
    plt.ylabel("Maximale zijwaartse g-kracht")
    plt.title("Zijwaartse g-kracht per bochtradius")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()

resultaten = resultaten_berekenen()
grafieken_maken(resultaten)

