
# Predicting Daily Bike Rental Demand with Advanced Multiple Linear Regression
# Bikesh Adhikari, Charan Reddy, Mayanka Sharma
# Spring 2026 — ASDS 6301 Advanced Regression Analysis
# The outputs will be saved in the "outputs" directory, and all figures will besaved
# in "outputs/figures". The script is designed to be run from the project root
# directory where "day.csv" is located.

options(stringsAsFactors = FALSE)

library(car)
library(MASS)
library(leaps)
library(glmnet)
library(lmtest)
library(corrplot)
library(nlme)

xgb_available <- requireNamespace("xgboost", quietly = TRUE)

data_path <- "day.csv"
project_root <- normalizePath(dirname(data_path))
outputs_dir <- file.path(project_root, "outputs")
figures_dir <- file.path(outputs_dir, "figures")

dir.create(outputs_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(figures_dir, recursive = TRUE, showWarnings = FALSE)

data <- read.csv(data_path)

# Basic preprocessing to match class-style regression workflows.
data$dteday <- as.Date(data$dteday)
data$season <- factor(data$season, levels = c(1, 2, 3, 4), labels = c("spring", "summer", "fall", "winter"))
data$weathersit <- factor(data$weathersit, levels = c(1, 2, 3, 4), labels = c("clear", "mist", "light_rain_snow", "heavy_rain_snow"))
data$yr <- factor(data$yr, levels = c(0, 1), labels = c("2011", "2012"))
data$mnth <- factor(data$mnth)
data$holiday <- factor(data$holiday)
data$weekday <- factor(data$weekday)
data$workingday <- factor(data$workingday)
data$temp2 <- data$temp^2

# ── Engineered flags to address influential observations ──────────────────────
# major_holiday: high-impact US holidays where binary holiday flag underestimates effect
major_holiday_dates <- as.Date(c(
  "2011-01-01", "2012-01-01",   # New Year's Day
  "2011-07-04", "2012-07-04",   # Independence Day
  "2011-11-24", "2012-11-22",   # Thanksgiving (4th Thursday Nov)
  "2011-12-25", "2012-12-25",   # Christmas
  "2011-12-26", "2012-12-26"    # Boxing Day
))
data$major_holiday <- factor(as.integer(data$dteday %in% major_holiday_dates))

numeric_for_eda <- data[, c("cnt", "temp", "atemp", "hum", "windspeed", "casual", "registered")]
temp_atemp_cor <- cor(data$temp, data$atemp)
cat("cor(temp, atemp):", temp_atemp_cor, "\n")

# Remove atemp after confirming the very high correlation with temp.
data <- dplyr::select(data, -atemp)

# GLS-based EDA on the reduced dataset, following the same class workflow used for serial correlation checks.
data$obs_index <- seq_len(nrow(data))
gls_eda_model <- gls(
  cnt ~ temp + hum + windspeed,
  data = data,
  correlation = corAR1(form = ~ obs_index),
  method = "ML"
)
res_gls_eda <- residuals(gls_eda_model, type = "normalized")

png(file.path(figures_dir, "eda_gls_plot.png"), width = 1200, height = 800, res = 160)
plot(
  fitted(gls_eda_model), res_gls_eda,
  main = "GLS residuals vs fitted",
  xlab = "Fitted values",
  ylab = "Normalized residuals",
  pch = 19,
  col = rgb(0, 0, 0, 0.35)
)
abline(h = 0, col = "red", lwd = 2)
dev.off()

png(file.path(figures_dir, "eda_gls_acf.png"), width = 1200, height = 800, res = 160)
acf(res_gls_eda, main = "ACF of GLS normalized residuals")
dev.off()

png(file.path(figures_dir, "eda_pairs_numeric.png"), width = 1400, height = 1200, res = 160)
pairs(numeric_for_eda, main = "EDA: Numeric Variable Pairs")
dev.off()

png(file.path(figures_dir, "eda_correlation_matrix.png"), width = 1200, height = 1000, res = 160)
corrplot(cor(numeric_for_eda), method = "color", type = "upper", tl.col = "black", tl.cex = 0.8)
dev.off()

png(file.path(figures_dir, "eda_cnt_histogram.png"), width = 1200, height = 800, res = 160)
hist(data$cnt, breaks = 25, col = "lightblue", border = "white", main = "Distribution of Daily Rentals (cnt)", xlab = "cnt")
dev.off()

png(file.path(figures_dir, "eda_cnt_by_season.png"), width = 1200, height = 800, res = 160)
boxplot(cnt ~ season, data = data, col = "wheat", main = "cnt by Season", xlab = "Season", ylab = "Daily rentals")
dev.off()

# Boxplot: 2011 vs 2012
yr_cols <- c("2011" = "#2a9d8f", "2012" = "#e76f51")
png(file.path(figures_dir, "eda_cnt_by_year.png"), width = 1000, height = 800, res = 160)
boxplot(cnt ~ yr, data = data,
        col    = yr_cols,
        border = "#1e3d59",
        main   = "Daily Rentals: 2011 vs 2012",
        xlab   = "Year", ylab = "Daily Rentals (cnt)",
        boxwex = 0.5, outline = TRUE,
        outpch = 19, outcex = 0.6,
        outcol = adjustcolor("#1e3d59", 0.4))
yr_means <- tapply(data$cnt, data$yr, mean)
points(1:2, yr_means, pch = 18, cex = 1.8, col = "white")
text(1:2, yr_means + 280,
     labels = paste0("Mean\n", round(yr_means)),
     col = "#1e3d59", font = 2, cex = 0.82)
diff_mean <- round(yr_means["2012"] - yr_means["2011"])
mtext(paste0("+", diff_mean, " bikes/day  (",
             round(diff_mean / yr_means["2011"] * 100), "% increase)"),
      side = 3, line = 0.3, cex = 0.9, col = "#1e3d59", font = 2)
dev.off()

# Bar chart of median cnt by month with line overlay
month_med <- tapply(data$cnt, as.integer(as.character(data$mnth)), median)
png(file.path(figures_dir, "eda_cnt_by_month.png"), width = 1200, height = 800, res = 160)
bp <- barplot(month_med,
              names.arg = month.abb,
              col       = "#1e3d59",
              border    = NA,
              ylim      = c(0, max(month_med) * 1.18),
              main      = "Median Daily Rentals by Month",
              xlab      = "Month",
              ylab      = "Median Daily Rentals (cnt)",
              las       = 1)
lines(bp, month_med, col = "#2a9d8f", lwd = 2.5, type = "b", pch = 19, cex = 0.9)
text(bp, month_med + 130, labels = round(month_med), cex = 0.72, col = "#333333", font = 2)
peak_idx <- which.max(month_med)
arrows(bp[peak_idx], month_med[peak_idx] + 500,
       bp[peak_idx], month_med[peak_idx] + 150,
       length = 0.1, col = "#e76f51", lwd = 2)
text(bp[peak_idx], month_med[peak_idx] + 580,
     paste0("Peak: ", month.abb[peak_idx]),
     col = "#e76f51", font = 2, cex = 0.85)
dev.off()

# Time series of daily cnt over 2 years, coloured by season, with LOESS trend and Sandy annotation.
season_cols <- c(spring = "#66C2A5", summer = "#FC8D62", fall = "#8DA0CB", winter = "#E78AC3")
png(file.path(figures_dir, "eda_cnt_timeseries.png"), width = 1600, height = 800, res = 160)
plot(data$dteday, data$cnt,
     type  = "n",
     xlab  = "Date", ylab = "Daily Rentals (cnt)",
     main  = "Daily Bike Rentals Over Time (2011–2012)",
     ylim  = c(0, max(data$cnt) * 1.08))
grid(col = "grey90", lty = 1)
for (s in levels(data$season)) {
  sub  <- data[data$season == s, ]
  sub  <- sub[order(sub$dteday), ]
  gaps <- c(1, diff(as.numeric(sub$dteday)))
  sub$seg <- cumsum(gaps > 10)          # new segment whenever gap > 10 days
  for (g in unique(sub$seg)) {
    seg <- sub[sub$seg == g, ]
    if (nrow(seg) > 1)
      lines(seg$dteday, seg$cnt, col = season_cols[s], lwd = 1.2)
    points(seg$dteday, seg$cnt,
           col = adjustcolor(season_cols[s], 0.5), pch = 19, cex = 0.5)
  }
}
lines(lowess(data$dteday, data$cnt, f = 0.15), col = "#1e3d59", lwd = 2.5)
sandy_date <- as.Date("2012-10-29")
sandy_cnt  <- data$cnt[data$dteday == sandy_date]
points(sandy_date, sandy_cnt, col = "firebrick", pch = 8, cex = 1.8, lwd = 2)
text(sandy_date, sandy_cnt + 320,
     "Hurricane Sandy\ncnt = 22", col = "firebrick", cex = 0.72, font = 2)
legend("topleft",
       legend = c(names(season_cols), "LOESS trend"),
       col    = c(unname(season_cols), "#1e3d59"),
       lwd    = c(2, 2, 2, 2, 2.5),
       pch    = c(19, 19, 19, 19, NA),
       pt.cex = 0.8, bty = "n", cex = 0.82)
dev.off()

png(file.path(figures_dir, "eda_cnt_vs_temp.png"), width = 1200, height = 800, res = 160)
plot(data$temp, data$cnt, pch = 19, col = rgb(0, 0, 1, 0.25), xlab = "Normalized temperature", ylab = "Daily rentals", main = "cnt vs temp")
lines(lowess(data$temp, data$cnt), col = "red", lwd = 2)
dev.off()

slr_predictors <- c("temp", "hum", "windspeed")
slr_summary <- data.frame()
for (pred in slr_predictors) {
  m <- lm(as.formula(paste("cnt ~", pred)), data = data)
  s <- summary(m)
  slr_summary <- rbind(
    slr_summary,
    data.frame(
      predictor = pred,
      slope = coef(m)[2],
      p_value = s$coefficients[2, 4],
      r_squared = s$r.squared,
      adj_r_squared = s$adj.r.squared,
      stringsAsFactors = FALSE
    )
  )

  png(file.path(figures_dir, paste0("slr_cnt_vs_", pred, ".png")), width = 1200, height = 800, res = 160)
  plot(
    data[[pred]], data$cnt,
    pch = 19,
    col = rgb(0, 0, 1, 0.25),
    xlab = pred,
    ylab = "cnt",
    main = paste("SLR: cnt vs", pred)
  )
  abline(m, col = "red", lwd = 2)
  dev.off()
}
saveRDS(slr_summary, file.path(outputs_dir, "slr_summary.rds"))

full_formula <- cnt ~ temp + temp2 + hum + windspeed + season + yr +
  mnth + holiday + weekday + workingday + weathersit + season:temp

# Enhanced formula adds major_holiday flag and season:weathersit interaction
# to address model weakness on high-impact holidays and season-dependent weather effects.
enhanced_formula <- cnt ~ temp + temp2 + hum + windspeed + season + yr +
  mnth + holiday + major_holiday + weekday + workingday +
  weathersit + season:temp + season:weathersit

full_model          <- lm(full_formula,     data = data)
enhanced_model      <- lm(enhanced_formula, data = data)
numeric_terms_formula <- ~ temp + temp2 + hum + windspeed

# Nested ANOVA sequence (adds blocks of predictors in a class-style progression).
nested_m0 <- lm(cnt ~ temp + temp2 + hum + windspeed, data = data)
nested_m1 <- update(nested_m0, . ~ . + season + yr + mnth)
nested_m2 <- update(nested_m1, . ~ . + holiday + weekday + workingday + weathersit)
nested_m3 <- update(nested_m2, . ~ . + season:temp)

nested_seq <- list(
  list(from = "M0_numeric", to = "M1_plus_season_yr_mnth", anova = anova(nested_m0, nested_m1)),
  list(from = "M1_plus_season_yr_mnth", to = "M2_plus_calendar_weather", anova = anova(nested_m1, nested_m2)),
  list(from = "M2_plus_calendar_weather", to = "M3_plus_interaction", anova = anova(nested_m2, nested_m3))
)
saveRDS(nested_seq, file.path(outputs_dir, "nested_anova_sequence.rds"))

nested_anova_summary <- do.call(
  rbind,
  lapply(nested_seq, function(x) {
    a <- x$anova
    data.frame(
      from_model = x$from,
      to_model = x$to,
      df_diff = unname(a$Df[2]),
      rss_diff = unname(a[["Sum of Sq"]][2]),
      f_stat = unname(a$F[2]),
      p_value = unname(a$`Pr(>F)`[2]),
      stringsAsFactors = FALSE
    )
  })
)
saveRDS(nested_anova_summary, file.path(outputs_dir, "nested_anova_summary.rds"))

png(file.path(figures_dir, "nested_anova_ftest.png"), width = 1400, height = 800, res = 160)
{
  steps  <- c("M0 → M1\n(+ Season, Yr, Mnth)", "M1 → M2\n(+ Holiday, Weekday, Weather)", "M2 → M3\n(+ Season × Temp)")
  fvals  <- nested_anova_summary$f_stat
  pvals  <- nested_anova_summary$p_value
  plabs  <- ifelse(pvals < 0.001, "p < 0.001", paste0("p = ", round(pvals, 4)))
  cols   <- c("#2a9d8f", "#e9c46a", "#e76f51")
  par(mar = c(5, 5, 4, 2))
  bp <- barplot(fvals, names.arg = steps, col = cols, border = NA,
                ylim = c(0, max(fvals) * 1.25),
                main = "Nested ANOVA F-Tests: Sequential Model Building",
                ylab = "F-statistic", xlab = "",
                cex.names = 0.9, cex.axis = 0.9, cex.lab = 1.0, cex.main = 1.1)
  text(bp, fvals + max(fvals) * 0.03,
       labels = paste0("F = ", round(fvals, 1), "\n", plabs),
       cex = 0.85, font = 2, col = "#1e3d59")
}
dev.off()

png(file.path(figures_dir, "full_model_diagnostics.png"), width = 1400, height = 1200, res = 160)
par(mfrow = c(2, 2))
plot(full_model)
par(mfrow = c(1, 1))
dev.off()

png(file.path(figures_dir, "full_model_residual_plots.png"), width = 1400, height = 900, res = 160)
par(mfrow = c(2, 2), mar = c(4, 4, 3, 1))
for (pred in c("temp", "temp2", "hum", "windspeed")) {
  plot(data[[pred]], rstandard(full_model),
       pch = 19, col = rgb(0, 0, 0, 0.3), cex = 0.6,
       xlab = pred, ylab = "Standardized residuals",
       main = paste("Residuals vs", pred))
  abline(h = 0, col = "red", lty = 2, lwd = 1.5)
  lines(lowess(data[[pred]], rstandard(full_model)), col = "blue", lwd = 1.5)
}
par(mfrow = c(1, 1))
dev.off()

png(file.path(figures_dir, "full_model_avplots_numeric.png"), width = 1400, height = 1200, res = 160)
avPlots(full_model, terms = numeric_terms_formula)
dev.off()

numeric_core_model <- nested_m0
png(file.path(figures_dir, "full_model_marginal_plots_numeric.png"), width = 1400, height = 1200, res = 160)
marginalModelPlots(numeric_core_model)
dev.off()

vif_df <- tryCatch({
  vif_values <- vif(full_model)
  data.frame(term = names(vif_values), vif = as.numeric(vif_values), row.names = NULL)
}, error = function(e) {
  message("Full-model VIF failed due to aliased coefficients; using core numeric predictors for VIF check.")
  core_values <- vif(numeric_core_model)
  data.frame(term = names(core_values), vif = as.numeric(core_values), row.names = NULL)
})
saveRDS(vif_df, file.path(outputs_dir, "vif_table.rds"))

bp <- bptest(full_model)
sh <- shapiro.test(residuals(full_model))

diag_tests <- data.frame(
  test = c("Breusch-Pagan", "Shapiro-Wilk"),
  statistic = c(unname(bp$statistic), unname(sh$statistic)),
  p_value = c(bp$p.value, sh$p.value)
)
saveRDS(diag_tests, file.path(outputs_dir, "diagnostic_tests.rds"))

# ── Influential observation analysis ─────────────────────────────────────────
cooks_d    <- cooks.distance(full_model)
threshold  <- 4 / nrow(data)
influential_idx <- which(cooks_d > threshold)

influential_obs <- data.frame(
  obs_index   = influential_idx,
  date        = data$dteday[influential_idx],
  season      = as.character(data$season[influential_idx]),
  weathersit  = as.character(data$weathersit[influential_idx]),
  cnt         = data$cnt[influential_idx],
  fitted      = round(fitted(full_model)[influential_idx], 1),
  residual    = round(residuals(full_model)[influential_idx], 1),
  cooks_d     = round(cooks_d[influential_idx], 4),
  threshold   = round(threshold, 4),
  row.names   = NULL
)
saveRDS(influential_obs, file.path(outputs_dir, "influential_observations.rds"))
cat("Influential observations (Cook's D > 4/n =", round(threshold, 4), "):", nrow(influential_obs), "\n")
print(influential_obs[, c("obs_index","date","season","weathersit","cnt","fitted","residual","cooks_d")])

# Plot: Cook's Distance with threshold line
top10_idx <- influential_idx[order(cooks_d[influential_idx], decreasing = TRUE)[1:min(10, length(influential_idx))]]
png(file.path(figures_dir, "cooks_distance.png"), width = 1400, height = 700, res = 160)
plot(cooks_d, type = "h", col = ifelse(cooks_d > threshold, "firebrick", "steelblue"),
     ylab = "Cook's Distance", xlab = "Observation Index",
     main = paste0("Cook's Distance  |  Threshold = 4/n = ", round(threshold, 4),
                   "  |  Flagged: ", sum(cooks_d > threshold), " obs"))
abline(h = threshold, col = "firebrick", lty = 2, lwd = 1.5)
text(top10_idx, cooks_d[top10_idx],
     labels = top10_idx, pos = 3, cex = 0.7, col = "firebrick", font = 2)
dev.off()

# Refit model without influential observations and compare
data_clean  <- data[-influential_idx, ]
full_model_clean <- lm(full_formula, data = data_clean)
fs_orig  <- summary(full_model)
fs_clean <- summary(full_model_clean)

influence_comparison <- data.frame(
  metric       = c("N observations", "Adj R²", "Residual SE", "F-statistic"),
  full_model   = c(nrow(data),
                   round(fs_orig$adj.r.squared, 4),
                   round(fs_orig$sigma, 2),
                   round(fs_orig$fstatistic[1], 2)),
  clean_model  = c(nrow(data_clean),
                   round(fs_clean$adj.r.squared, 4),
                   round(fs_clean$sigma, 2),
                   round(fs_clean$fstatistic[1], 2))
)
saveRDS(influence_comparison, file.path(outputs_dir, "influence_comparison.rds"))
cat("\nModel comparison — with vs without influential observations:\n")
print(influence_comparison)

# ── Enhanced model: compare full vs enhanced on full dataset ──────────────────
fs_enh <- summary(enhanced_model)
enhanced_comparison <- data.frame(
  metric      = c("N observations", "Adj R²", "Residual SE", "F-statistic", "AIC", "BIC"),
  full_model  = c(nrow(data),
                  round(fs_orig$adj.r.squared,  4),
                  round(fs_orig$sigma,          2),
                  round(fs_orig$fstatistic[1],  2),
                  round(AIC(full_model),         1),
                  round(BIC(full_model),         1)),
  enhanced_model = c(nrow(data),
                     round(fs_enh$adj.r.squared,  4),
                     round(fs_enh$sigma,          2),
                     round(fs_enh$fstatistic[1],  2),
                     round(AIC(enhanced_model),   1),
                     round(BIC(enhanced_model),   1))
)
saveRDS(enhanced_comparison, file.path(outputs_dir, "enhanced_model_comparison.rds"))
cat("\nFull vs Enhanced model comparison:\n")
print(enhanced_comparison)

# Check whether new terms are jointly significant
anova_enh <- anova(full_model, enhanced_model)
saveRDS(anova_enh, file.path(outputs_dir, "enhanced_model_anova.rds"))
cat("\nNested ANOVA: full vs enhanced model:\n")
print(anova_enh)

# Plot: Cook's Distance AFTER enhancement — check if influential obs reduced
cooks_enh     <- cooks.distance(enhanced_model)
threshold_enh <- 4 / nrow(data)
png(file.path(figures_dir, "cooks_distance_enhanced.png"), width = 1400, height = 700, res = 160)
plot(cooks_enh, type = "h",
     col  = ifelse(cooks_enh > threshold_enh, "firebrick", "steelblue"),
     ylab = "Cook's Distance", xlab = "Observation Index",
     main = paste0("Cook's Distance — Enhanced Model  |  Flagged: ",
                   sum(cooks_enh > threshold_enh), " obs (was ",
                   sum(cooks_d > threshold), ")"))
abline(h = threshold_enh, col = "firebrick", lty = 2, lwd = 1.5)
dev.off()
cat("\nInfluential obs in enhanced model:", sum(cooks_enh > threshold_enh),
    "(was", sum(cooks_d > threshold), "in full model)\n")

bc <- boxcox(full_model, plotit = FALSE)
lambda_hat <- bc$x[which.max(bc$y)]
saveRDS(data.frame(lambda_boxcox = lambda_hat), file.path(outputs_dir, "boxcox_lambda.rds"))

png(file.path(figures_dir, "boxcox_profile.png"), width = 1200, height = 800, res = 160)
{
  bc_plot <- boxcox(full_model, plotit = TRUE)
  # Mark optimal lambda
  abline(v = lambda_hat, col = "firebrick", lty = 2, lwd = 2)
  # Mark sqrt lambda = 0.5
  abline(v = 0.5, col = "darkgreen", lty = 3, lwd = 2)
  # Callout text
  text(lambda_hat, min(bc_plot$y) + diff(range(bc_plot$y)) * 0.08,
       paste0("λ = ", round(lambda_hat, 2), " (optimal)"),
       col = "firebrick", cex = 0.85, font = 2, adj = -0.05)
  text(0.5, min(bc_plot$y) + diff(range(bc_plot$y)) * 0.20,
       "λ = 0.5 (√cnt)\nwithin 95% CI —\npractical choice",
       col = "darkgreen", cex = 0.8, font = 2, adj = 1.05)
  legend("topright",
         legend = c(paste0("Optimal λ = ", round(lambda_hat, 2)), "√ transform λ = 0.5"),
         col = c("firebrick", "darkgreen"), lty = c(2, 3), lwd = 2, cex = 0.85, bty = "n")
}
dev.off()

step_aic <- step(full_model, direction = "both", trace = 0)

png(file.path(figures_dir, "step_aic_avplots_numeric.png"), width = 1400, height = 1200, res = 160)
avPlots(step_aic, terms = numeric_terms_formula)
dev.off()

subset_model <- regsubsets(cnt ~ temp + temp2 + hum + windspeed, data = data, nvmax = 4, method = "exhaustive")
subset_sum <- summary(subset_model)
subset_df <- data.frame(
  model_size = 1:4,
  adj_r2 = subset_sum$adjr2,
  cp = subset_sum$cp,
  bic = subset_sum$bic
)
saveRDS(subset_df, file.path(outputs_dir, "all_subsets_summary.rds"))

x <- model.matrix(full_formula, data = data)[, -1]
y <- data$cnt
set.seed(6301)
cv_lasso <- cv.glmnet(x, y, alpha = 1, nfolds = 10)
cv_ridge <- cv.glmnet(x, y, alpha = 0, nfolds = 10)
cv_enet <- cv.glmnet(x, y, alpha = 0.5, nfolds = 10)

png(file.path(figures_dir, "cv_lasso.png"), width = 1200, height = 800, res = 160)
plot(cv_lasso)
dev.off()

png(file.path(figures_dir, "cv_ridge.png"), width = 1200, height = 800, res = 160)
plot(cv_ridge)
dev.off()

png(file.path(figures_dir, "cv_elastic_net.png"), width = 1200, height = 800, res = 160)
plot(cv_enet)
dev.off()

png(file.path(figures_dir, "cv_regularization_combined.png"), width = 1400, height = 800, res = 160)
{
  cols <- c("LASSO" = "#2a9d8f", "Ridge" = "#e76f51", "Elastic Net" = "#e9c46a")
  models_cv <- list("LASSO" = cv_lasso, "Ridge" = cv_ridge, "Elastic Net" = cv_enet)

  all_ll  <- unlist(lapply(models_cv, function(m) -log(m$lambda)))
  all_cvm <- unlist(lapply(models_cv, function(m) m$cvm))
  all_up  <- unlist(lapply(models_cv, function(m) m$cvup))
  all_lo  <- unlist(lapply(models_cv, function(m) m$cvlo))

  par(mar = c(5, 5, 4, 2))
  plot(NULL,
       xlim = range(all_ll), ylim = c(min(all_lo) * 0.97, max(all_up) * 1.03),
       xlab = expression(-log(lambda)), ylab = "Mean Squared Error",
       main = "10-Fold CV MSE: LASSO vs Ridge vs Elastic Net",
       cex.main = 1.1, cex.lab = 1.0, cex.axis = 0.9)
  grid(col = "grey90", lty = 1)

  # fixed label positions to avoid overlap
  label_x <- c("LASSO" = -1.5, "Ridge" = -3.5, "Elastic Net" = 0.8)
  label_y_frac <- c("LASSO" = 0.55, "Ridge" = 0.75, "Elastic Net" = 0.45)
  y_range_val <- diff(range(all_cvm))
  y_min_val   <- min(all_cvm)

  for (nm in names(models_cv)) {
    m    <- models_cv[[nm]]
    ll   <- -log(m$lambda)
    cvm  <- m$cvm
    cvlo <- m$cvlo
    cvup <- m$cvup
    col  <- cols[nm]

    segments(ll, cvlo, ll, cvup, col = adjustcolor(col, 0.35), lwd = 1)
    points(ll, cvm, col = col, pch = 19, cex = 0.5)

    abline(v = -log(m$lambda.min), col = col, lty = 2, lwd = 1.5)

    min_idx <- which.min(cvm)
    px <- ll[min_idx]
    py <- cvm[min_idx]
    points(px, py, col = col, pch = 18, cex = 2)

    # label at fixed position with leader line
    lx <- label_x[nm]
    ly <- y_min_val + y_range_val * label_y_frac[nm]
    segments(lx, ly, px, py, col = adjustcolor(col, 0.5), lwd = 1, lty = 3)
    text(lx, ly, labels = paste0(nm, "\nλ = ", round(m$lambda.min, 2)),
         col = col, cex = 0.8, font = 2, adj = 0.5)
  }
  legend("topright", legend = names(cols), col = cols,
         lwd = 2, pch = 18, pt.cex = 1.5, cex = 0.85, bty = "n")
}
dev.off()

lasso_fit <- glmnet(x, y, alpha = 1, lambda = cv_lasso$lambda.min)
ridge_fit <- glmnet(x, y, alpha = 0, lambda = cv_ridge$lambda.min)
enet_fit <- glmnet(x, y, alpha = 0.5, lambda = cv_enet$lambda.min)

saveRDS(
  data.frame(
    model = c("lasso", "ridge", "elastic_net"),
    lambda_min = c(cv_lasso$lambda.min, cv_ridge$lambda.min, cv_enet$lambda.min),
    cv_rmse = c(sqrt(min(cv_lasso$cvm)), sqrt(min(cv_ridge$cvm)), sqrt(min(cv_enet$cvm)))
  ),
  file.path(outputs_dir, "regularization_cv_summary.rds")
)

coef_to_df <- function(coef_obj) {
  m <- as.matrix(coef_obj)
  data.frame(term = rownames(m), estimate = m[, 1], row.names = NULL)
}
saveRDS(coef_to_df(coef(lasso_fit)), file.path(outputs_dir, "lasso_coefficients.rds"))
saveRDS(coef_to_df(coef(ridge_fit)), file.path(outputs_dir, "ridge_coefficients.rds"))
saveRDS(coef_to_df(coef(enet_fit)), file.path(outputs_dir, "elastic_net_coefficients.rds"))

set.seed(6301)
idx <- sample.int(nrow(data), size = floor(0.8 * nrow(data)))
train <- data[idx, ]
test <- data[-idx, ]

full_train     <- lm(full_formula,     data = train)
enhanced_train <- lm(enhanced_formula, data = train)
step_aic_train <- step(full_train, direction = "both", trace = 0)
step_bic_train <- step(full_train, direction = "both", k = log(nrow(train)), trace = 0)
log_train <- lm(update(full_formula, log(cnt) ~ .), data = train)
sqrt_train <- lm(update(full_formula, sqrt(cnt) ~ .), data = train)

# ── Sqrt model diagnostics (always generated — champion model) ────────────────
png(file.path(figures_dir, "sqrt_model_diagnostics.png"), width = 1400, height = 1200, res = 160)
par(mfrow = c(2, 2))
plot(sqrt_train, main = "")
par(mfrow = c(1, 1))
dev.off()

bp_sqrt <- bptest(sqrt_train)
sh_sqrt <- shapiro.test(residuals(sqrt_train))
saveRDS(
  data.frame(
    test      = c("Breusch-Pagan", "Shapiro-Wilk"),
    statistic = c(unname(bp_sqrt$statistic), unname(sh_sqrt$statistic)),
    p_value   = c(bp_sqrt$p.value, sh_sqrt$p.value)
  ),
  file.path(outputs_dir, "diagnostic_tests_sqrt.rds")
)

x_train <- model.matrix(full_formula, data = train)[, -1]
y_train <- train$cnt
x_test <- model.matrix(full_formula, data = test)[, -1]
y_test <- test$cnt

cv_lasso_train <- cv.glmnet(x_train, y_train, alpha = 1, nfolds = 10)
cv_ridge_train <- cv.glmnet(x_train, y_train, alpha = 0, nfolds = 10)
cv_enet_train <- cv.glmnet(x_train, y_train, alpha = 0.5, nfolds = 10)
lasso_train <- glmnet(x_train, y_train, alpha = 1, lambda = cv_lasso_train$lambda.min)
ridge_train <- glmnet(x_train, y_train, alpha = 0, lambda = cv_ridge_train$lambda.min)
enet_train <- glmnet(x_train, y_train, alpha = 0.5, lambda = cv_enet_train$lambda.min)

rmse <- function(actual, pred) sqrt(mean((actual - pred)^2))
mae  <- function(actual, pred) mean(abs(actual - pred))
mse  <- function(actual, pred) mean((actual - pred)^2)

save_acf_plot <- function(residual_vector, filename, title) {
  png(file.path(figures_dir, filename), width = 1200, height = 800, res = 160)
  acf(residual_vector, main = title)
  dev.off()
}

pred_full     <- predict(full_train,     newdata = test)
pred_enhanced <- predict(enhanced_train, newdata = test)
pred_step_aic <- predict(step_aic_train, newdata = test)
pred_step_bic <- predict(step_bic_train, newdata = test)
pred_log <- exp(predict(log_train, newdata = test))
pred_sqrt <- pmax(0, predict(sqrt_train, newdata = test)^2)
pred_lasso <- as.numeric(predict(lasso_train, newx = x_test))
pred_ridge <- as.numeric(predict(ridge_train, newx = x_test))
pred_enet <- as.numeric(predict(enet_train, newx = x_test))

pred_xgb <- NA_real_
if (xgb_available) {
  set.seed(6301)
  xgb_train_matrix <- xgboost::xgb.DMatrix(data = x_train, label = y_train)
  xgb_test_matrix <- xgboost::xgb.DMatrix(data = x_test, label = y_test)

  # Tune a small random subset of hyperparameter combinations with CV + early stopping.
  tuning_grid_full <- expand.grid(
    max_depth = c(3L, 5L, 7L),
    eta = c(0.03, 0.05, 0.1),
    min_child_weight = c(1, 5),
    subsample = c(0.7, 0.9),
    colsample_bytree = c(0.7, 0.9),
    KEEP.OUT.ATTRS = FALSE,
    stringsAsFactors = FALSE
  )
  n_candidates <- min(10L, nrow(tuning_grid_full))
  tuning_grid <- tuning_grid_full[sample.int(nrow(tuning_grid_full), n_candidates), , drop = FALSE]

  tuning_results <- vector("list", nrow(tuning_grid))
  for (i in seq_len(nrow(tuning_grid))) {
    p <- tuning_grid[i, ]
    cv_i <- tryCatch(
      xgboost::xgb.cv(
        params = list(
          objective = "reg:squarederror",
          eval_metric = "rmse",
          max_depth = as.integer(p$max_depth),
          eta = as.numeric(p$eta),
          min_child_weight = as.numeric(p$min_child_weight),
          subsample = as.numeric(p$subsample),
          colsample_bytree = as.numeric(p$colsample_bytree)
        ),
        data = xgb_train_matrix,
        nrounds = 400,
        nfold = 5,
        early_stopping_rounds = 30,
        showsd = FALSE,
        verbose = 0
      ),
      error = function(e) NULL
    )

    if (is.null(cv_i) || is.null(cv_i$evaluation_log) || nrow(cv_i$evaluation_log) == 0) {
      tuning_results[[i]] <- data.frame(
        max_depth = as.integer(p$max_depth),
        eta = as.numeric(p$eta),
        min_child_weight = as.numeric(p$min_child_weight),
        subsample = as.numeric(p$subsample),
        colsample_bytree = as.numeric(p$colsample_bytree),
        best_nrounds = NA_integer_,
        best_valid_rmse = Inf,
        stringsAsFactors = FALSE
      )
      next
    }

    eval_log_i <- cv_i$evaluation_log
    if (!("test_rmse_mean" %in% names(eval_log_i)) || !("iter" %in% names(eval_log_i))) {
      best_iter_i <- NA_integer_
      best_score_i <- Inf
    } else {
      best_row_i <- which.min(eval_log_i$test_rmse_mean)
      best_iter_i <- as.integer(eval_log_i$iter[best_row_i])
      best_score_i <- as.numeric(eval_log_i$test_rmse_mean[best_row_i])
      if (!is.finite(best_score_i)) {
        best_score_i <- Inf
      }
    }

    tuning_results[[i]] <- data.frame(
      max_depth = as.integer(p$max_depth),
      eta = as.numeric(p$eta),
      min_child_weight = as.numeric(p$min_child_weight),
      subsample = as.numeric(p$subsample),
      colsample_bytree = as.numeric(p$colsample_bytree),
      best_nrounds = as.integer(best_iter_i),
      best_valid_rmse = as.numeric(best_score_i),
      stringsAsFactors = FALSE
    )
  }

  tuning_results_df <- do.call(rbind, tuning_results)
  tuning_results_df <- tuning_results_df[order(tuning_results_df$best_valid_rmse), , drop = FALSE]
  finite_rows <- is.finite(tuning_results_df$best_valid_rmse)
  if (any(finite_rows)) {
    best_xgb <- tuning_results_df[which(finite_rows)[1L], , drop = FALSE]
  } else {
    best_xgb <- data.frame(
      max_depth = 6L,
      eta = 0.05,
      min_child_weight = 1,
      subsample = 0.8,
      colsample_bytree = 0.8,
      best_nrounds = 300L,
      best_valid_rmse = NA_real_,
      stringsAsFactors = FALSE
    )
    message("XGBoost tuning did not converge; using fallback default parameters.")
  }

  saveRDS(tuning_results_df, file.path(outputs_dir, "xgboost_tuning_results.rds"))
  saveRDS(best_xgb, file.path(outputs_dir, "xgboost_tuning_best.rds"))

  xgb_fit <- xgboost::xgb.train(
    params = list(
      objective = "reg:squarederror",
      eval_metric = "rmse",
      max_depth = as.integer(best_xgb$max_depth),
      eta = as.numeric(best_xgb$eta),
      min_child_weight = as.numeric(best_xgb$min_child_weight),
      subsample = as.numeric(best_xgb$subsample),
      colsample_bytree = as.numeric(best_xgb$colsample_bytree)
    ),
    data = xgb_train_matrix,
    nrounds = as.integer(best_xgb$best_nrounds),
    verbose = 0
  )

  pred_xgb <- as.numeric(predict(xgb_fit, newdata = xgb_test_matrix))

  xgb_imp <- xgboost::xgb.importance(model = xgb_fit)
  png(file.path(figures_dir, "xgboost_feature_importance.png"), width = 1200, height = 800, res = 160)
  xgboost::xgb.plot.importance(xgb_imp, top_n = 15, rel_to_first = TRUE)
  dev.off()

  shap_contrib <- predict(xgb_fit, newdata = xgb_train_matrix, predcontrib = TRUE)
  shap_df <- as.data.frame(shap_contrib)
  if ("BIAS" %in% names(shap_df)) {
    shap_df <- shap_df[, names(shap_df) != "BIAS", drop = FALSE]
  }
  shap_global <- sort(colMeans(abs(shap_df)), decreasing = TRUE)
  saveRDS(data.frame(feature = names(shap_global), mean_abs_shap = as.numeric(shap_global)),
          file.path(outputs_dir, "xgboost_shap_global.rds"))

  top_shap <- head(shap_global[names(shap_global) != "(Intercept)"], 10)
  png(file.path(figures_dir, "xgboost_shap_global.png"), width = 1200, height = 800, res = 160)
  barplot(
    rev(top_shap),
    horiz = TRUE,
    las = 1,
    col = "#2a9d8f",
    xlab = "Mean |SHAP contribution| (rentals/day)",
    main = "XGBoost: Top 10 Predictors by SHAP Importance",
    cex.names = 0.85, cex.axis = 0.85, cex.main = 1.0
  )
  dev.off()

  # Combined figure: SHAP importance (left) + actual vs predicted (right)
  png(file.path(figures_dir, "xgboost_combined.png"), width = 1600, height = 800, res = 160)
  par(mfrow = c(1, 2), mar = c(5, 8, 4, 2))

  # Panel 1: SHAP importance
  shap_top10 <- head(shap_global[names(shap_global) != "(Intercept)"], 10)
  bar_cols <- colorRampPalette(c("#2a9d8f", "#264653"))(10)
  barplot(rev(shap_top10), horiz = TRUE, las = 1,
          col = rev(bar_cols), border = NA,
          xlab = "Mean |SHAP| (rentals/day)",
          main = "Feature Importance (SHAP)",
          cex.names = 0.8, cex.axis = 0.8, cex.main = 1.0)
  abline(v = 0, col = "gray60", lty = 2)

  # Panel 2: Actual vs Predicted on test set
  par(mar = c(5, 5, 4, 2))
  lims <- range(c(y_test, pred_xgb), na.rm = TRUE)
  plot(y_test, pred_xgb,
       pch = 19, col = adjustcolor("#e76f51", 0.5), cex = 0.7,
       xlim = lims, ylim = lims,
       xlab = "Actual cnt (test set)",
       ylab = "Predicted cnt (XGBoost)",
       main = "Actual vs Predicted — Test Set",
       cex.main = 1.0, cex.lab = 0.9)
  abline(0, 1, col = "#264653", lwd = 2, lty = 2)
  legend("topleft", legend = paste0("Test RMSE = ", round(sqrt(mean((y_test - pred_xgb)^2)), 1)),
         bty = "n", cex = 0.85, text.font = 2)

  par(mfrow = c(1, 1))
  dev.off()

  # Local SHAP values for first test observation using native xgboost contributions.
  shap_local <- predict(xgb_fit, newdata = xgb_test_matrix, predcontrib = TRUE)[1L, ]
  shap_local_df <- data.frame(
    feature = names(shap_local),
    shap_value = as.numeric(shap_local),
    stringsAsFactors = FALSE
  )

  bias_value <- shap_local_df$shap_value[shap_local_df$feature == "BIAS"]
  shap_local_features <- shap_local_df[shap_local_df$feature != "BIAS", , drop = FALSE]
  shap_local_features$abs_shap <- abs(shap_local_features$shap_value)
  shap_local_features <- shap_local_features[order(shap_local_features$abs_shap, decreasing = TRUE), , drop = FALSE]
  top_local <- head(shap_local_features, 15)

  png(file.path(figures_dir, "xgboost_shap_local.png"), width = 1200, height = 800, res = 160)
  barplot(
    rev(top_local$shap_value),
    names.arg = rev(top_local$feature),
    horiz = TRUE,
    las = 1,
    col = ifelse(rev(top_local$shap_value) >= 0, "forestgreen", "firebrick"),
    xlab = "SHAP contribution to prediction",
    main = "XGBoost Local SHAP: First Test Observation"
  )
  abline(v = 0, lty = 2, col = "gray40")
  dev.off()

  saveRDS(
    list(
      observation_index = 1L,
      predicted_value = pred_xgb[1L],
      bias = if (length(bias_value) == 1L) bias_value else NA_real_,
      sum_shap_plus_bias = sum(shap_local_features$shap_value) + if (length(bias_value) == 1L) bias_value else 0,
      feature_shap_values = shap_local_features
    ),
    file.path(outputs_dir, "xgboost_shap_local.rds")
  )
  message("Local SHAP interpretation (first test observation) saved.")
} else {
  message("xgboost package not installed; skipping XGBoost and SHAP outputs.")
}

comparison <- data.frame(
  model = c("Full OLS", "Enhanced OLS", "Step AIC", "Step BIC", "Log-Y OLS", "Sqrt-Y OLS", "LASSO", "Ridge", "Elastic Net", "XGBoost"),
  AIC = c(AIC(full_train), AIC(enhanced_train), AIC(step_aic_train), AIC(step_bic_train), AIC(log_train), AIC(sqrt_train), NA, NA, NA, NA),
  BIC = c(BIC(full_train), BIC(enhanced_train), BIC(step_aic_train), BIC(step_bic_train), BIC(log_train), BIC(sqrt_train), NA, NA, NA, NA),
  Adj_R2 = c(
    summary(full_train)$adj.r.squared,
    summary(enhanced_train)$adj.r.squared,
    summary(step_aic_train)$adj.r.squared,
    summary(step_bic_train)$adj.r.squared,
    summary(log_train)$adj.r.squared,
    summary(sqrt_train)$adj.r.squared,
    NA, NA, NA, NA
  ),
  Test_RMSE = c(
    rmse(y_test, pred_full),
    rmse(y_test, pred_enhanced),
    rmse(y_test, pred_step_aic),
    rmse(y_test, pred_step_bic),
    rmse(y_test, pred_log),
    rmse(y_test, pred_sqrt),
    rmse(y_test, pred_lasso),
    rmse(y_test, pred_ridge),
    rmse(y_test, pred_enet),
    if (xgb_available) rmse(y_test, pred_xgb) else NA_real_
  ),
  Test_MSE = c(
    mse(y_test, pred_full),
    mse(y_test, pred_enhanced),
    mse(y_test, pred_step_aic),
    mse(y_test, pred_step_bic),
    mse(y_test, pred_log),
    mse(y_test, pred_sqrt),
    mse(y_test, pred_lasso),
    mse(y_test, pred_ridge),
    mse(y_test, pred_enet),
    if (xgb_available) mse(y_test, pred_xgb) else NA_real_
  ),
  Test_MAE = c(
    mae(y_test, pred_full),
    mae(y_test, pred_enhanced),
    mae(y_test, pred_step_aic),
    mae(y_test, pred_step_bic),
    mae(y_test, pred_log),
    mae(y_test, pred_sqrt),
    mae(y_test, pred_lasso),
    mae(y_test, pred_ridge),
    mae(y_test, pred_enet),
    if (xgb_available) mae(y_test, pred_xgb) else NA_real_
  )
)

saveRDS(comparison, file.path(outputs_dir, "model_comparison.rds"))

png(file.path(figures_dir, "model_test_rmse.png"), width = 1400, height = 900, res = 160)
{
  mc_sorted <- comparison[order(comparison$Test_RMSE), ]
  bar_cols <- ifelse(mc_sorted$model == "XGBoost", "#e76f51",
               ifelse(mc_sorted$model == "Sqrt-Y OLS", "#2a9d8f", "gray75"))
  par(mar = c(7, 5, 4, 2))
  bp <- barplot(
    mc_sorted$Test_RMSE,
    names.arg = mc_sorted$model,
    las = 2, col = bar_cols, border = NA,
    ylim = c(550, max(mc_sorted$Test_RMSE) * 1.08),
    ylab = "Test RMSE (rentals/day)",
    main = "Model Comparison by Test RMSE (sorted ascending)",
    cex.names = 0.82, cex.axis = 0.85, cex.main = 1.0,
    xpd = FALSE
  )
  text(bp, mc_sorted$Test_RMSE + 4,
       labels = round(mc_sorted$Test_RMSE, 1),
       cex = 0.75, font = 2,
       col = ifelse(mc_sorted$model == "XGBoost", "#e76f51",
              ifelse(mc_sorted$model == "Sqrt-Y OLS", "#2a9d8f", "gray40")))
  legend("topleft",
         legend = c("XGBoost (best overall)", "√Y OLS (best regression)", "Other models"),
         fill = c("#e76f51", "#2a9d8f", "gray75"), border = NA,
         bty = "n", cex = 0.8)
}
dev.off()

best_idx <- which.min(comparison$Test_RMSE)
best_model_name <- comparison$model[best_idx]
saveRDS(data.frame(best_model = best_model_name), file.path(outputs_dir, "selected_model.rds"))

if (best_model_name == "Full OLS") {
  final_coef <- data.frame(term = names(coef(full_train)), estimate = unname(coef(full_train)))
  best_pred <- pred_full
} else if (best_model_name == "Step AIC") {
  final_coef <- data.frame(term = names(coef(step_aic_train)), estimate = unname(coef(step_aic_train)))
  best_pred <- pred_step_aic
} else if (best_model_name == "Step BIC") {
  final_coef <- data.frame(term = names(coef(step_bic_train)), estimate = unname(coef(step_bic_train)))
  best_pred <- pred_step_bic
} else if (best_model_name == "Log-Y OLS") {
  final_coef <- data.frame(term = names(coef(log_train)), estimate = unname(coef(log_train)))
  best_pred <- pred_log
} else if (best_model_name == "Sqrt-Y OLS") {
  final_coef <- data.frame(term = names(coef(sqrt_train)), estimate = unname(coef(sqrt_train)))
  best_pred <- pred_sqrt
} else if (best_model_name == "LASSO") {
  final_coef <- coef_to_df(coef(lasso_train))
  best_pred <- pred_lasso
} else if (best_model_name == "Elastic Net") {
  final_coef <- coef_to_df(coef(enet_train))
  best_pred <- pred_enet
} else if (best_model_name == "XGBoost") {
  final_coef <- data.frame(term = "tree_ensemble", estimate = NA_real_)
  best_pred <- pred_xgb
} else {
  final_coef <- coef_to_df(coef(ridge_train))
  best_pred <- pred_ridge
}
saveRDS(final_coef, file.path(outputs_dir, "final_model_coefficients.rds"))

png(file.path(figures_dir, "actual_vs_pred_best_model.png"), width = 1200, height = 800, res = 160)
plot(
  y_test, best_pred,
  pch = 19,
  col = rgb(0, 0.4, 0, 0.35),
  xlab = "Actual cnt",
  ylab = "Predicted cnt",
  main = paste("Actual vs Predicted:", best_model_name)
)
abline(0, 1, col = "red", lwd = 2)
dev.off()

# Dedicated √Y OLS actual vs predicted figure for Slide 17
png(file.path(figures_dir, "actual_vs_pred_sqrt_ols.png"), width = 1200, height = 800, res = 160)
{
  lims <- range(c(y_test, pred_sqrt), na.rm = TRUE)
  plot(y_test, pred_sqrt,
       pch = 19, col = adjustcolor("#2a9d8f", 0.5), cex = 0.8,
       xlim = lims, ylim = lims,
       xlab = "Actual cnt (test set)",
       ylab = "Predicted cnt (√Y OLS)",
       main = "Actual vs Predicted — √Y OLS (Test Set)",
       cex.main = 1.0, cex.lab = 0.9)
  abline(0, 1, col = "#264653", lwd = 2, lty = 2)
  rmse_sqrt <- round(sqrt(mean((y_test - pred_sqrt)^2)), 1)
  mae_sqrt  <- round(mean(abs(y_test - pred_sqrt)), 1)
  legend("topleft",
         legend = c(paste0("Test RMSE = ", rmse_sqrt), paste0("Test MAE  = ", mae_sqrt)),
         bty = "n", cex = 0.85, text.font = 2)
}
dev.off()

if (best_model_name %in% c("Full OLS", "Step AIC", "Step BIC", "Log-Y OLS", "Sqrt-Y OLS")) {
  png(file.path(figures_dir, "best_model_residuals.png"), width = 1400, height = 1200, res = 160)
  par(mfrow = c(2, 2))
  if (best_model_name == "Full OLS") {
    plot(full_train)
  } else if (best_model_name == "Step AIC") {
    plot(step_aic_train)
  } else if (best_model_name == "Step BIC") {
    plot(step_bic_train)
  } else if (best_model_name == "Log-Y OLS") {
    plot(log_train)
  } else {
    plot(sqrt_train)
  }
  par(mfrow = c(1, 1))
  dev.off()
}

bp_sqrt <- bptest(sqrt_train)
sh_sqrt <- shapiro.test(residuals(sqrt_train))
diag_tests_sqrt <- data.frame(
  test      = c("Breusch-Pagan", "Shapiro-Wilk"),
  statistic = c(unname(bp_sqrt$statistic), unname(sh_sqrt$statistic)),
  p_value   = c(bp_sqrt$p.value, sh_sqrt$p.value)
)
saveRDS(diag_tests_sqrt, file.path(outputs_dir, "diagnostic_tests_sqrt.rds"))

# Residual ACF for non-baseline models (baseline = Full OLS).
save_acf_plot(residuals(step_aic_train), "acf_step_aic_residuals.png", "ACF: Step AIC residuals")
save_acf_plot(residuals(step_bic_train), "acf_step_bic_residuals.png", "ACF: Step BIC residuals")
save_acf_plot(residuals(log_train), "acf_log_model_residuals.png", "ACF: Log model residuals")
save_acf_plot(residuals(sqrt_train), "acf_sqrt_model_residuals.png", "ACF: Sqrt model residuals")
save_acf_plot(y_test - pred_lasso, "acf_lasso_residuals.png", "ACF: LASSO residuals (test)")
save_acf_plot(y_test - pred_ridge, "acf_ridge_residuals.png", "ACF: Ridge residuals (test)")
save_acf_plot(y_test - pred_enet, "acf_elastic_net_residuals.png", "ACF: Elastic Net residuals (test)")
if (xgb_available) {
  save_acf_plot(y_test - pred_xgb, "acf_xgboost_residuals.png", "ACF: XGBoost residuals (test)")
}

best_rmse_row <- comparison[comparison$model == best_model_name, , drop = FALSE]
saveRDS(best_rmse_row, file.path(outputs_dir, "best_model_metrics.rds"))

message("Analysis complete. Outputs saved in: ", outputs_dir)
