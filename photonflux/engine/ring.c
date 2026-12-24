/* One pass over the symbols of a self-heating ring (webapp/longrun.py): the
   real and imaginary part of its field and its temperature rise at the start of
   each of n symbols, in out. x holds those of the first, then the temperature's
   nodes per kelvin, the heating per |field|^2 and the part of the way to
   equilibrium it goes in one symbol. A row of table (cell, node, 8) maps a field
   to the next symbol's and gives its mean |field|^2. */
void pf_symbols(int n, const int *cell, const double *table, int nodes,
                const double *x, double *out) {
  double re = x[0], im = x[1], temp = x[2];
  for (int k = 0; k < n; k++) {
    *out++ = re; *out++ = im; *out++ = temp;
    const double node = temp * x[3];
    int lo = node < 0.0 ? 0 : (int)node;
    if (lo > nodes - 2) lo = nodes - 2;
    const double w = node - lo, *a = table + 8 * ((long)cell[k] * nodes + lo);
    double m[8];
    for (int i = 0; i < 8; i++) m[i] = a[i] * (1.0 - w) + a[i + 8] * w;
    const double mean = m[4] * (re * re + im * im) + 2.0 * (re * m[5] + im * m[6]) + m[7];
    const double next = m[0] * re - m[1] * im + m[2];
    im = m[0] * im + m[1] * re + m[3];
    re = next;
    temp += x[5] * (x[4] * mean - temp);
  }
}
