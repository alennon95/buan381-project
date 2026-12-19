# =====================================================================================
# Replication script (R) for the BUAN/ECON 381 model-selection activity (index.html)
#
# Re-estimates every model on the page from the cleaned data and the page's exported
# partition, then prints this script's value, the page's value and the difference for
# every number, flagging any difference beyond three significant digits.
#
#   Regression (Parts 1-4): County Health Rankings 2025, output life expectancy
#     - descriptive statistics and correlations
#     - polynomials of degree 1-4 in income, natural cubic spline (3 knots),
#       linear regression on five inputs, CART regression tree (depth 4)
#     - expected in-sample, cross-validated (K = 5) and holdout RMSE
#     - ridge and lasso on the optimal polynomial and the linear model (lambda tuned by CV),
#       spline knots 1-10 and tree depth 1-10 tuned by CV
#   Classification (Parts 5-8): UCI student dropout, output dropout (1/0)
#     - LPM (lm), logit and probit (glm), k-nearest neighbors (k = 15)
#     - accuracy (50% threshold) and AUC in-sample, cross-validated and on the holdout,
#       holdout confusion matrices
#     - ridge and lasso on the LPM and the logit, k tuned for kNN
#
# Defaults (the page's defaults): seed 381, exact 70/30 split, K = 5 folds, spline with
# SPLINE_KNOTS = 3 interior knots (Part 3; Part 4 tunes 1-10), tree depth 4, kNN k = 15.
#
# Where the files are found. Each file is looked for, in order, in
#   (1) the repository layout:  <repo>/data/clean/, <repo>/data/partitions/, <repo>/data/
#       where <repo> is the folder above scripts/ (buan381-project/), then
#   (2) the folder this script is in (a flat folder holding everything), then
#   (3) the working directory you run it from.
#   Cleaned data:  county_health_clean.csv, dropout_clean.csv                   (required)
#   Partitions:    regression_partition*.csv, classification_partition*.csv      (optional)
#                  The page's download buttons (Parts 3 and 7) name them like
#                  regression_partition_exact_seed381_train70_K5.csv; any name starting with
#                  regression_partition / classification_partition is accepted (newest wins).
#                  K is read from the fold column. Leave-one-out is not supported here.
#                  If none is found, the default partition is rebuilt with the page's own
#                  random number generator, which reproduces the same rows and folds.
#   Page values:   page_values*.csv from "Download every number on this page" (optional)
# Output: output/replication_R.csv next to the data (or next to this script in a flat
# folder); compared with output/replication_python.csv if that exists.
#
# Base R only.  Run from the repository root:  Rscript scripts/replication.R
# =====================================================================================

args <- commandArgs(trailingOnly = FALSE)
file_arg <- sub("^--file=", "", args[grepl("^--file=", args)])
HERE <- if (length(file_arg)) normalizePath(dirname(file_arg)) else getwd()
BASES <- unique(c(normalizePath(file.path(HERE, "..")), HERE, getwd()))   # repository root, the script's folder, the working directory
SEED <- 381; SHARE <- 0.70; K <- 5     # page defaults; K is replaced by the fold count in a partition file
SPLINE_KNOTS <- 3                      # default interior knots for the Part 3 spline (the page's default)

# First match for a file-name pattern (a regular expression) in BASES x subdirs; with several
# matches in one folder, the newest.
find_file <- function(pattern, subdirs) {
  for (b in BASES) for (s in subdirs) {
    folder <- if (nzchar(s)) file.path(b, s) else b
    if (!dir.exists(folder)) next
    hits <- list.files(folder, pattern = pattern, full.names = TRUE)
    if (length(hits)) return(hits[order(file.mtime(hits), decreasing = TRUE)][1])
  }
  NULL
}
need <- function(name) {
  f <- find_file(paste0("^", gsub(".", "\\.", name, fixed = TRUE), "$"), c("data/clean", ""))
  if (is.null(f)) stop(sprintf("Cannot find %s. Put it in data/clean/ (repository layout) or next to this script.", name))
  f
}

# ----------------------------------------------------------------------------- helpers
seqsum  <- function(v) Reduce(`+`, v, 0)               # left-to-right sum, as in the page's JavaScript
seqmean <- function(v) seqsum(v) / length(v)
sd1     <- function(v) sqrt(sum((v - mean(v))^2) / (length(v) - 1))
rmse    <- function(y, yhat) sqrt(mean((y - yhat)^2))
lstsq   <- function(X, y) as.numeric(qr.coef(qr(X), y))  # least squares by QR

# ----------------------------------------------------------------------------- the page's random number generator (mulberry32)
u32 <- function(x) x %% 4294967296
bitop <- function(a, b, f) {               # bitwise op on unsigned 32-bit values held as doubles
  ah <- a %/% 65536; al <- a %% 65536; bh <- b %/% 65536; bl <- b %% 65536
  f(ah, bh) * 65536 + f(al, bl)
}
xor32 <- function(a, b) bitop(a, b, bitwXor)
or32  <- function(a, b) bitop(a, b, bitwOr)
shr   <- function(a, k) a %/% 2^k
imul  <- function(a, b) {                  # (a * b) mod 2^32 without losing precision
  ah <- a %/% 65536; al <- a %% 65536; bh <- b %/% 65536; bl <- b %% 65536
  u32(al * bl + u32((ah * bl + al * bh) %% 65536 * 65536))
}
mulberry32 <- function(seed) {
  a <- u32(seed)
  function() {
    a <<- u32(a + 0x6D2B79F5)
    t <- a
    t <- imul(xor32(t, shr(t, 15)), or32(t, 1))
    t <- xor32(t, u32(t + imul(xor32(t, shr(t, 7)), or32(t, 61))))
    xor32(t, shr(t, 14)) / 4294967296
  }
}
page_shuffle <- function(v, rng) {
  for (i in seq(length(v), 2)) { j <- floor(rng() * i) + 1; tmp <- v[i]; v[i] <- v[j]; v[j] <- tmp }
  v
}
page_partition <- function(n, share = SHARE, seed = SEED, k = K) {
  perm <- page_shuffle(0:(n - 1), mulberry32(seed))
  n_train <- floor(share * n + 0.5)
  train <- sort(perm[1:n_train]) + 1; hold <- sort(perm[(n_train + 1):n]) + 1
  order <- page_shuffle(0:(length(train) - 1), mulberry32(seed + 1))
  fold <- integer(length(train)); fold[order + 1] <- ((seq_along(order) - 1) %% k) + 1
  list(train = train, hold = hold, fold = fold)
}
load_partition <- function(name, n) {      # rows in the file are numbered from 1
  f <- find_file(paste0("^", name, "_partition.*\\.csv$"), c("data/partitions", ""))
  if (!is.null(f)) {
    p <- read.csv(f, stringsAsFactors = FALSE)
    tr <- p[p$set == "train", ]; tr <- tr[order(tr$row), ]
    ho <- sort(p$row[p$set == "holdout"])
    fold <- as.integer(tr$fold)
    if (max(fold) == nrow(tr)) stop(sprintf("%s uses leave-one-out; the scripts replicate K-fold partitions only.", basename(f)))
    return(list(train = tr$row, hold = ho, fold = fold, K = max(fold), src = f))
  }
  p <- page_partition(n); p$K <- K; p$src <- "rebuilt with the page's generator (seed 381, 70%, K = 5)"; p
}

# ----------------------------------------------------------------------------- regression models
fit_poly <- function(x, y, d) {
  mu <- mean(x); s <- sd1(x)
  feats <- function(xx) outer((xx - mu) / s, 0:d, `^`)
  beta <- lstsq(feats(x), y)
  list(beta = beta, mu = mu, s = s, predict = function(xx) as.numeric(feats(xx) %*% beta))
}
quantile7 <- function(sv, q) { h <- (length(sv) - 1) * q; lo <- floor(h)
  if (lo + 1 < length(sv)) sv[lo + 1] + (h - lo) * (sv[lo + 2] - sv[lo + 1]) else sv[lo + 1] }
ns_basis <- function(x, interior, boundary) {      # natural cubic spline basis (ESL eq. 5.4-5.5)
  xi <- c(boundary[1], interior, boundary[2]); KK <- length(xi)
  c3 <- function(t) ifelse(t > 0, t^3, 0)
  dk <- function(k) (c3(x - xi[k]) - c3(x - xi[KK])) / (xi[KK] - xi[k])
  dK1 <- dk(KK - 1)
  cbind(1, x, sapply(seq_len(KK - 2), function(k) dk(k) - dK1))
}
fit_spline <- function(x, y, m) {
  sv <- sort(x); interior <- sapply(seq_len(m), function(j) quantile7(sv, j / (m + 1))); boundary <- c(sv[1], sv[length(sv)])
  beta <- lstsq(ns_basis(x, interior, boundary), y)
  list(beta = beta, knots = interior, predict = function(xx) as.numeric(ns_basis(xx, interior, boundary) %*% beta))
}
fit_linear <- function(X, y) {
  beta <- lstsq(cbind(1, X), y)
  list(beta = beta, predict = function(XX) as.numeric(beta[1] + XX %*% beta[-1]))
}
# CART regression tree with the page's rules: SSE criterion, midpoint thresholds, at least
# min_leaf rows per side, ties to the first input and the lowest threshold. Sums are
# accumulated left to right so near-ties break exactly as on the page.
fit_tree <- function(X, y, max_depth, min_leaf = 5) {
  p <- ncol(X); leaves <- 0
  build <- function(idx, depth) {
    n <- length(idx); m <- seqsum(y[idx]) / n; sse <- seqsum((y[idx] - m)^2)
    if (depth >= max_depth || n < 2 * min_leaf || sse <= 1e-12) { leaves <<- leaves + 1; return(list(leaf = TRUE, value = m)) }
    best <- sse - 1e-9 * (1 + sse); bj <- 0; bt <- 0
    for (j in 1:p) {
      ord <- idx[order(X[idx, j], idx)]
      d <- y[ord] - m; d2 <- d * d
      sl <- Reduce(`+`, d, accumulate = TRUE); sl2 <- Reduce(`+`, d2, accumulate = TRUE)
      sr <- Reduce(`-`, d, accumulate = TRUE, init = seqsum(d))[-1]
      sr2 <- Reduce(`-`, d2, accumulate = TRUE, init = seqsum(d2))[-1]
      k <- 1:(n - 1); nl <- k; nr <- n - k; xs <- X[ord, j]
      ok <- nl >= min_leaf & nr >= min_leaf & xs[k] != xs[k + 1]
      if (!any(ok)) next
      s <- (sl2[k] - sl[k] * sl[k] / nl) + (sr2[k] - sr[k] * sr[k] / nr)
      s[!ok] <- Inf
      kk <- which.min(s)                    # first position with the lowest SSE
      if (s[kk] < best) { best <- s[kk]; bj <- j; bt <- (xs[kk] + xs[kk + 1]) / 2 }
    }
    if (bj == 0) { leaves <<- leaves + 1; return(list(leaf = TRUE, value = m)) }
    L <- idx[X[idx, bj] <= bt]; R <- idx[X[idx, bj] > bt]
    list(leaf = FALSE, j = bj, t = bt, left = build(L, depth + 1), right = build(R, depth + 1))
  }
  root <- build(seq_len(nrow(X)), 0)
  predict <- function(XX) apply(XX, 1, function(r) { nd <- root; while (!nd$leaf) nd <- if (r[nd$j] <= nd$t) nd$left else nd$right; nd$value })
  list(root = root, leaves = leaves, predict = predict)
}
cv_rmse <- function(train, fold, fit, pred, y)
  seqmean(sapply(1:K, function(f) { fi <- train[fold != f]; vi <- train[fold == f]; rmse(y[vi], pred(fit(fi), vi)) }))

# ----------------------------------------------------------------------------- ridge and lasso (standardized features, intercept unpenalized)
prepare_pen <- function(F, y) {
  F <- as.matrix(F); mu <- colMeans(F); sdv <- apply(F, 2, sd1)
  Z <- sweep(sweep(F, 2, mu), 2, sdv, "/"); yb <- mean(y); n <- length(y)
  list(mu = mu, sd = sdv, yb = yb, A = crossprod(Z) / n, c = as.numeric(crossprod(Z, y - yb)) / n)
}
soft <- function(u, t) sign(u) * max(abs(u) - t, 0)
lasso_cd <- function(A, c, lam, init = NULL) {
  p <- length(c); b <- if (is.null(init)) numeric(p) else init
  for (sweep_ in 1:100000) {
    maxd <- 0
    for (j in 1:p) { u <- c[j] - (sum(A[j, ] * b) - A[j, j] * b[j]); nb <- soft(u, lam / 2) / A[j, j]
      maxd <- max(maxd, abs(nb - b[j])); b[j] <- nb }
    if (maxd < 1e-12) break
  }
  b
}
solve_pen <- function(P, method, lam, init = NULL) {
  bs <- if (lam == 0) solve(P$A, P$c) else if (method == "ridge") solve(P$A + lam * diag(length(P$c)), P$c) else lasso_cd(P$A, P$c, lam, init)
  bo <- bs / P$sd; b0 <- P$yb - sum(bo * P$mu)
  list(bs = bs, orig = c(b0, bo), predict = function(F) as.numeric(b0 + as.matrix(F) %*% bo))
}
lambda_grid <- function(method, c) {
  lmax <- 2 * max(abs(c))
  lo <- if (method == "ridge") 1e-4 else 1e-4 * lmax; hi <- if (method == "ridge") 100 else lmax
  c(0, lo * (hi / lo)^((0:39) / 39))
}

# ----------------------------------------------------------------------------- classification models
confusion <- function(y, p, thr = 0.5) {
  cl <- as.integer(p >= thr)
  tp <- sum(cl == 1 & y == 1); tn <- sum(cl == 0 & y == 0); fp <- sum(cl == 1 & y == 0); fn <- sum(cl == 0 & y == 1)
  list(tp = tp, tn = tn, fp = fp, fn = fn, acc = (tp + tn) / length(y), sens = tp / (tp + fn), spec = tn / (tn + fp))
}
auc <- function(y, p) { r <- rank(p); n1 <- sum(y == 1); n0 <- length(y) - n1
  (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0) }       # Mann-Whitney: ties count one half
scores <- function(y, p) { s <- confusion(y, p); s$auc <- auc(y, p); s }
fit_glm <- function(X, y, link) {
  d <- data.frame(y = y, X)
  g <- glm(y ~ ., data = d, family = binomial(link = link), control = glm.control(epsilon = 1e-14, maxit = 100))
  b <- unname(coef(g))
  F <- if (link == "logit") plogis else pnorm
  list(beta = b, iterations = g$iter, prob = function(XX) as.numeric(F(b[1] + as.matrix(XX) %*% b[-1])))
}
# k-nearest neighbors: inputs standardized with the fitting rows; squared distances rounded
# to 1e-10; ties go to the fitting row that comes first; the nearest max_k are kept.
knn_fit <- function(X, y, max_k = 51) {
  mu <- colMeans(X); sdv <- apply(X, 2, sd1); Z <- sweep(sweep(X, 2, mu), 2, sdv, "/")
  list(mu = mu, sd = sdv, Z = Z, y = y, max_k = min(max_k, nrow(X)))
}
knn_neighbors <- function(m, XX) {
  Q <- sweep(sweep(XX, 2, m$mu), 2, m$sd, "/"); ids <- seq_len(nrow(m$Z)); Zt <- t(m$Z)
  t(apply(Q, 1, function(q) { d2 <- colSums((Zt - q)^2); d2 <- floor(d2 * 1e10 + 0.5) / 1e10; order(d2, ids)[1:m$max_k] }))
}
knn_prob <- function(m, nb, k) rowSums(matrix(m$y[nb[, 1:k, drop = FALSE]], nrow = nrow(nb))) / k
prepare_logit <- function(F, y) { F <- as.matrix(F); mu <- colMeans(F); sdv <- apply(F, 2, sd1)
  list(Z = sweep(sweep(F, 2, mu), 2, sdv, "/"), mu = mu, sd = sdv, y = y) }
# Penalized logit by Newton steps (IRLS); each step minimizes
# (1/2n) sum w (u - b0 - z'b)^2 + lam * P(b): ridge exactly, lasso by coordinate descent.
solve_pen_logit <- function(P, method, lam, init = NULL) {
  Z <- P$Z; y <- P$y; n <- nrow(Z); p <- ncol(Z); X <- cbind(1, Z)
  b <- if (is.null(init)) c(log(mean(y) / (1 - mean(y))), numeric(p)) else init
  for (it in 1:200) {
    eta <- as.numeric(X %*% b); pi <- 1 / (1 + exp(-eta)); w <- pmax(pi * (1 - pi), 1e-10); u <- eta + (y - pi) / w
    M <- crossprod(X, X * w) / n; cc <- as.numeric(crossprod(X, w * u)) / n
    if (method == "ridge" || lam == 0) {
      D <- diag(p + 1); D[1, 1] <- 0
      nb <- solve(M + (if (method == "ridge") 2 * lam * D else 0), cc)
    } else {
      nb <- b
      for (sweep_ in 1:100000) {
        nb0 <- (cc[1] - sum(M[1, -1] * nb[-1])) / M[1, 1]; maxd <- abs(nb0 - nb[1]); nb[1] <- nb0
        for (j in 2:(p + 1)) { rho <- cc[j] - (sum(M[j, ] * nb) - M[j, j] * nb[j]); v <- soft(rho, lam) / M[j, j]
          maxd <- max(maxd, abs(v - nb[j])); nb[j] <- v }
        if (maxd < 1e-13) break
      }
    }
    change <- max(abs(nb - b)); b <- nb
    if (change < 1e-10) break
  }
  bo <- b[-1] / P$sd; c0 <- b[1] - sum(bo * P$mu)
  list(bs = b[-1], full = b, prob = function(F) as.numeric(1 / (1 + exp(-(c0 + as.matrix(F) %*% bo)))))
}
logit_lambda_grid <- function(method, P) {
  lmax <- max(abs(crossprod(P$Z, P$y - mean(P$y)) / length(P$y)))
  lo <- if (method == "ridge") 1e-4 else 1e-4 * lmax; hi <- if (method == "ridge") 10 else lmax
  c(0, lo * (hi / lo)^((0:39) / 39))
}
pick_best <- function(acc, au) { b <- 1
  for (i in seq_along(acc)[-1]) {
    if (acc[i] > acc[b] + 1e-12) b <- i
    else if (abs(acc[i] - acc[b]) <= 1e-12 && au[i] >= au[b] - 1e-12) b <- i
  }
  b }

V <- list()
put <- function(name, v) V[[name]] <<- v

# ============================================================================= REGRESSION
REG_FILE <- need("county_health_clean.csv")
reg <- read.csv(REG_FILE, colClasses = c(fips = "character"))
REG_IN <- c("income_k", "some_college", "uninsured", "unemployment", "rural")
for (k in c("life_exp", REG_IN)) { v <- reg[[k]]; put(sprintf("reg_desc.%s.mean", k), mean(v)); put(sprintf("reg_desc.%s.median", k), median(v)); put(sprintf("reg_desc.%s.sd", k), sd1(v)) }
for (k in REG_IN) put(sprintf("reg_desc.corr_life_exp.%s", k), cor(reg[[k]], reg$life_exp))
y <- reg$life_exp; x <- reg$income_k; X <- as.matrix(reg[, REG_IN])
pr <- load_partition("regression", nrow(reg)); tr <- pr$train; ho <- pr$hold; fold <- pr$fold; K <- pr$K
put("reg.n_train", length(tr)); put("reg.n_hold", length(ho))

defs <- list()
for (d in 1:4) local({ dd <- d; defs[[paste0("deg", dd)]] <<- list(fit = function(i) fit_poly(x[i], y[i], dd), pred = function(m, i) m$predict(x[i])) })
defs$spline <- list(fit = function(i) fit_spline(x[i], y[i], SPLINE_KNOTS), pred = function(m, i) m$predict(x[i]))
defs$linear <- list(fit = function(i) fit_linear(X[i, ], y[i]), pred = function(m, i) m$predict(X[i, , drop = FALSE]))
defs$tree   <- list(fit = function(i) fit_tree(X[i, ], y[i], 4), pred = function(m, i) m$predict(X[i, , drop = FALSE]))
RES <- list()
for (id in names(defs)) {
  D <- defs[[id]]; m <- D$fit(tr)
  RES[[id]] <- list(model = m, ins = rmse(y[tr], D$pred(m, tr)), ho = rmse(y[ho], D$pred(m, ho)), cv = cv_rmse(tr, fold, D$fit, D$pred, y))
  if (!is.null(m$beta)) for (kk in seq_along(m$beta)) put(sprintf("reg.%s.beta%d", id, kk - 1), m$beta[kk])
  put(sprintf("reg.%s.e_in", id), RES[[id]]$ins); put(sprintf("reg.%s.e_cv", id), RES[[id]]$cv); put(sprintf("reg.%s.e_out", id), RES[[id]]$ho)
}
put("reg.poly_mean", RES$deg1$model$mu); put("reg.poly_sd", RES$deg1$model$s)
for (j in seq_along(RES$spline$model$knots)) put(sprintf("reg.spline.knot%d", j), RES$spline$model$knots[j])
tree <- RES$tree$model
put("reg.tree.leaves", tree$leaves); put("reg.tree.root_input", REG_IN[tree$root$j]); put("reg.tree.root_threshold", tree$root$t)
cvs <- sapply(1:4, function(d) RES[[paste0("deg", d)]]$cv)
opt <- which(cvs <= min(cvs) * 1.01)[1]; put("reg.optimal_degree", opt)
best <- paste0("deg", opt)
for (id in c("spline", "linear", "tree")) if (RES[[id]]$cv < RES[[best]]$cv) best <- id
put("reg.selected", best)

# Part 4: tuning
pm <- RES[[paste0("deg", opt)]]$model
feat <- list(poly = function(i) outer((x[i] - pm$mu) / pm$s, 1:opt, `^`), linear = function(i) X[i, , drop = FALSE])
for (model in c("poly", "linear")) for (method in c("ridge", "lasso")) {
  F <- feat[[model]]; Pall <- prepare_pen(F(tr), y[tr]); grid <- lambda_grid(method, Pall$c)
  fits <- list(); ins <- hos <- numeric(0); prev <- NULL
  for (g in seq_along(grid)) { m <- solve_pen(Pall, method, grid[g], prev); prev <- m$bs; fits[[g]] <- m
    ins[g] <- rmse(y[tr], m$predict(F(tr))); hos[g] <- rmse(y[ho], m$predict(F(ho))) }
  ferr <- matrix(NA, length(grid), K)
  for (f in 1:K) { fi <- tr[fold != f]; vi <- tr[fold == f]; P <- prepare_pen(F(fi), y[fi]); pv <- NULL
    for (g in seq_along(grid)) { m <- solve_pen(P, method, grid[g], pv); pv <- m$bs; ferr[g, f] <- rmse(y[vi], m$predict(F(vi))) } }
  cv <- apply(ferr, 1, seqmean); b <- which.min(cv); pre <- sprintf("reg_tune.%s.%s", model, method)
  put(paste0(pre, ".lambda"), grid[b]); put(paste0(pre, ".e_in"), ins[b]); put(paste0(pre, ".e_cv"), cv[b]); put(paste0(pre, ".e_out"), hos[b])
  for (j in seq_along(fits[[b]]$bs)) put(sprintf("%s.bstd%d", pre, j), fits[[b]]$bs[j])
  for (j in seq_along(fits[[b]]$orig)) put(sprintf("%s.borig%d", pre, j - 1), fits[[b]]$orig[j])
  ols <- if (model == "poly") pm$beta else RES$linear$model$beta
  cat(sprintf("lambda = 0 check, %s %s: largest difference from least squares = %.2e\n", model, method, max(abs(fits[[1]]$orig - ols))))
}
for (model in c("spline", "tree")) {
  sfit <- if (model == "spline") function(i, v) fit_spline(x[i], y[i], v) else function(i, v) fit_tree(X[i, ], y[i], v)
  pred <- if (model == "spline") function(m, i) m$predict(x[i]) else function(m, i) m$predict(X[i, , drop = FALSE])
  cvl <- numeric(10)
  for (g in 1:10) { m <- sfit(tr, g); cvl[g] <- cv_rmse(tr, fold, function(i) sfit(i, g), pred, y)
    put(sprintf("reg_tune.%s.%d.e_in", model, g), rmse(y[tr], pred(m, tr))); put(sprintf("reg_tune.%s.%d.e_cv", model, g), cvl[g])
    put(sprintf("reg_tune.%s.%d.e_out", model, g), rmse(y[ho], pred(m, ho))) }
  put(sprintf("reg_tune.%s.best", model), which.min(cvl))
}
cat("Regression done.\n")

# ============================================================================= CLASSIFICATION
CLS_FILE <- need("dropout_clean.csv")
cls <- read.csv(CLS_FILE)
CLS_IN <- c("age", "admission_grade", "prev_grade", "scholarship", "male", "displaced", "daytime")
for (k in c("dropout", CLS_IN)) { v <- cls[[k]]; put(sprintf("cls_desc.%s.mean", k), mean(v)); put(sprintf("cls_desc.%s.median", k), median(v)); put(sprintf("cls_desc.%s.sd", k), sd1(v)) }
for (k in CLS_IN) put(sprintf("cls_desc.corr_dropout.%s", k), cor(cls[[k]], cls$dropout))
yc <- cls$dropout; Xc <- as.matrix(cls[, CLS_IN])
pc <- load_partition("classification", nrow(cls)); tr <- pc$train; ho <- pc$hold; fold <- pc$fold; K <- pc$K
put("cls.n_train", length(tr)); put("cls.n_hold", length(ho))

fitters <- list(lpm = function(X, y) { m <- fit_linear(X, y); list(beta = m$beta, prob = m$predict) },
                logit = function(X, y) fit_glm(X, y, "logit"), probit = function(X, y) fit_glm(X, y, "probit"))
CR <- list()
for (id in names(fitters)) {
  m <- fitters[[id]](Xc[tr, ], yc[tr]); accs <- aucs <- numeric(K)
  for (f in 1:K) { fi <- tr[fold != f]; vi <- tr[fold == f]; mm <- fitters[[id]](Xc[fi, ], yc[fi]); pv <- mm$prob(Xc[vi, ])
    accs[f] <- confusion(yc[vi], pv)$acc; aucs[f] <- auc(yc[vi], pv) }
  CR[[id]] <- list(model = m, ins = scores(yc[tr], m$prob(Xc[tr, ])), ho = scores(yc[ho], m$prob(Xc[ho, ])), cvAcc = seqmean(accs), cvAuc = seqmean(aucs))
  for (kk in seq_along(m$beta)) put(sprintf("cls.%s.beta%d", id, kk - 1), m$beta[kk])
  if (id != "lpm") cat(sprintf("%s: glm converged in %d iterations\n", id, m$iterations))
}
kn <- knn_fit(Xc[tr, ], yc[tr]); nb_tr <- knn_neighbors(kn, Xc[tr, ]); nb_ho <- knn_neighbors(kn, Xc[ho, ])
cv_nb <- lapply(1:K, function(f) { fi <- tr[fold != f]; vi <- tr[fold == f]; mm <- knn_fit(Xc[fi, ], yc[fi]); list(y = yc[vi], nb = knn_neighbors(mm, Xc[vi, ]), m = mm) })
knn_scores <- function(k) list(ins = scores(yc[tr], knn_prob(kn, nb_tr, k)), ho = scores(yc[ho], knn_prob(kn, nb_ho, k)),
  cvAcc = seqmean(sapply(cv_nb, function(c_) confusion(c_$y, knn_prob(c_$m, c_$nb, k))$acc)),
  cvAuc = seqmean(sapply(cv_nb, function(c_) auc(c_$y, knn_prob(c_$m, c_$nb, k)))))
CR$knn <- knn_scores(15)
for (id in c("lpm", "logit", "probit", "knn")) { x_ <- CR[[id]]
  put(sprintf("cls.%s.in.acc", id), x_$ins$acc); put(sprintf("cls.%s.in.auc", id), x_$ins$auc)
  put(sprintf("cls.%s.cv.acc", id), x_$cvAcc); put(sprintf("cls.%s.cv.auc", id), x_$cvAuc)
  put(sprintf("cls.%s.out.acc", id), x_$ho$acc); put(sprintf("cls.%s.out.auc", id), x_$ho$auc)
  for (q in c("tp", "tn", "fp", "fn", "sens", "spec")) put(sprintf("cls.%s.out.%s", id, q), x_$ho[[q]]) }
sel <- "lpm"; for (id in c("logit", "probit", "knn")) if (CR[[id]]$cvAcc > CR[[sel]]$cvAcc + 1e-12) sel <- id
put("cls.selected", sel)

# Part 8: tuning
for (model in c("lpm", "logit")) for (method in c("ridge", "lasso")) {
  is_logit <- model == "logit"
  prep <- if (is_logit) prepare_logit else prepare_pen
  solve_ <- if (is_logit) function(P, lam, init) solve_pen_logit(P, method, lam, init) else function(P, lam, init) solve_pen(P, method, lam, init)
  prob <- if (is_logit) function(m, F) m$prob(F) else function(m, F) m$predict(F)
  nxt <- function(m) if (is_logit) m$full else m$bs
  Pall <- prep(Xc[tr, ], yc[tr]); grid <- if (is_logit) logit_lambda_grid(method, Pall) else lambda_grid(method, Pall$c)
  fits <- list(); hos <- hoau <- numeric(0); prev <- NULL
  for (g in seq_along(grid)) { m <- solve_(Pall, grid[g], prev); prev <- nxt(m); fits[[g]] <- m; ph <- prob(m, Xc[ho, ])
    hos[g] <- confusion(yc[ho], ph)$acc; hoau[g] <- auc(yc[ho], ph) }
  cva <- cvu <- matrix(NA, length(grid), K)
  for (f in 1:K) { fi <- tr[fold != f]; vi <- tr[fold == f]; P <- prep(Xc[fi, ], yc[fi]); pv <- NULL
    for (g in seq_along(grid)) { m <- solve_(P, grid[g], pv); pv <- nxt(m); p_ <- prob(m, Xc[vi, ])
      cva[g, f] <- confusion(yc[vi], p_)$acc; cvu[g, f] <- auc(yc[vi], p_) } }
  ca <- apply(cva, 1, seqmean); cu <- apply(cvu, 1, seqmean); b <- pick_best(ca, cu); pre <- sprintf("cls_tune.%s.%s", model, method)
  put(paste0(pre, ".lambda"), grid[b]); put(paste0(pre, ".cv.acc"), ca[b]); put(paste0(pre, ".cv.auc"), cu[b])
  put(paste0(pre, ".out.acc"), hos[b]); put(paste0(pre, ".out.auc"), hoau[b])
  for (j in seq_along(fits[[b]]$bs)) put(sprintf("%s.bstd%d", pre, j), fits[[b]]$bs[j])
  cat(sprintf("lambda = 0 check, %s %s: largest slope difference from the unpenalized fit = %.2e\n", model, method,
              max(abs(fits[[1]]$bs / Pall$sd - CR[[model]]$model$beta[-1]))))
}
K_GRID <- seq(1, 51, 2); ks <- lapply(K_GRID, knn_scores)
b <- pick_best(sapply(ks, `[[`, "cvAcc"), sapply(ks, `[[`, "cvAuc"))
put("cls_tune.knn.k", K_GRID[b]); put("cls_tune.knn.cv.acc", ks[[b]]$cvAcc); put("cls_tune.knn.cv.auc", ks[[b]]$cvAuc)
put("cls_tune.knn.out.acc", ks[[b]]$ho$acc); put("cls_tune.knn.out.auc", ks[[b]]$ho$auc)
cat("Classification done.\n\n")

# ============================================================================= COMPARISON
# Agreement to three significant digits: relative difference at most 5e-4 (or both essentially zero).
agree <- function(a, b) {
  na <- suppressWarnings(as.numeric(a)); nb <- suppressWarnings(as.numeric(b))
  if (is.na(na) || is.na(nb)) return(identical(as.character(a), as.character(b)))
  abs(na - nb) <= 5e-4 * abs(nb) || abs(na - nb) < 1e-9
}
fmtv <- function(v) if (is.character(v)) v else formatC(v, digits = 12, format = "g")
OUT <- if (basename(dirname(REG_FILE)) == "clean") file.path(dirname(dirname(dirname(REG_FILE))), "output") else file.path(dirname(REG_FILE), "output")
dir.create(OUT, showWarnings = FALSE)
mine <- data.frame(name = names(V), value = sapply(V, fmtv), stringsAsFactors = FALSE)
write.csv(mine, file.path(OUT, "replication_R.csv"), row.names = FALSE, quote = FALSE)
cat("Files used:\n")
cat(sprintf("  data:       %s\n              %s\n", REG_FILE, CLS_FILE))
cat(sprintf("  partitions: regression from %s (K = %d)\n              classification from %s (K = %d)\n", pr$src, pr$K, pc$src, pc$K))
cat(sprintf("  spline:     %d interior knots (Part 3 default)\n", SPLINE_KNOTS))
cat(sprintf("Wrote %d values to output/replication_R.csv\n\n", length(V)))

pv_file <- find_file("^page_values.*\\.csv$", c("data", ""))
if (!is.null(pv_file)) {
  cat(sprintf("  page values: %s\n\n", pv_file))
  page <- read.csv(pv_file, colClasses = "character"); pg <- setNames(page$value, page$name)
  shared <- intersect(names(V), names(pg)); bad <- 0; w <- max(nchar(shared))
  cat(sprintf("%-*s  %14s  %14s  %11s\n", w, "name", "R", "page", "difference"))
  for (nm in shared) {
    a <- V[[nm]]; p_ <- pg[[nm]]; ok <- agree(a, p_); bad <- bad + !ok
    pn <- suppressWarnings(as.numeric(p_))
    if (is.character(a) || is.na(pn)) cat(sprintf("%-*s  %14s  %14s  %11s  %s\n", w, nm, a, p_, "", if (ok) "" else "<-- DIFFERS"))
    else cat(sprintf("%-*s  %14.6g  %14.6g  %11.2e  %s\n", w, nm, a, pn, a - pn, if (ok) "" else "<-- DIFFERS"))
  }
  cat(sprintf("\nCompared %d values with the page: %d differ beyond three significant digits.\n", length(shared), bad))
} else cat("data/page_values.csv not found: download it from Part 9 of the page to compare.\n")

py_file <- file.path(OUT, "replication_python.csv")
if (file.exists(py_file)) {
  py <- read.csv(py_file, colClasses = "character"); pyv <- setNames(py$value, py$name)
  shared <- intersect(names(V), names(pyv))
  nd <- sum(!sapply(shared, function(nm) agree(V[[nm]], pyv[[nm]])))
  cat(sprintf("Compared %d values with the Python script: %d differ beyond three significant digits.\n", length(shared), nd))
}
