# GLM Assignment: R template
# set seed for reproducibility
set.seed(2026)
library(knitr)

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#             ---- Part I: simulating and fitting functions ----
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

# Task 1: function to fit logistic regression model using IRLS
fit_logistic <- function(X, y) {
  X <- as.matrix(X)
  
  # Starting values for the coefficients
  beta <- rep(0, ncol(X))
  
  for (i in 1:100) {
    # Calculate the current probabilities
    eta <- as.vector(X %*% beta)
    pi <- 1 / (1 + exp(-eta))
    
    # Calculate weights and pseudodata
    w <- pi * (1 - pi)
    z <- eta + (y - pi) / w
    
    # Update the coefficients using weighted least squares
    info_mat <- t(X) %*% (w * X)
    beta_new <- as.vector(solve(info_mat, t(X) %*% (w * z)))
    
    # Calculate the change, then replace the old coefficients
    change <- max(abs(beta_new - beta))
    beta <- beta_new
    
    if (change < 1e-8) {
      break
    }
  }
  
  if (change >= 1e-8) {
    stop("IRLS did not converge.")
  }
  
  # Calculate information at the final coefficient estimates
  eta <- as.vector(X %*% beta)
  pi <- 1 / (1 + exp(-eta))
  w <- pi * (1 - pi)
  info_mat <- t(X) %*% (w * X)
  
  return(list(beta = beta, info_mat = info_mat))
}

# Task 2: function to simulate data from logistic regression

sim_logistic <- function(X, beta) {
  X <- as.matrix(X)
  
  eta <- as.vector(X %*% beta)
  pi <- 1 / (1 + exp(-eta))
  
  # Independent Bernoulli draws: a binomial distribution with size = 1.
  y <- rbinom(n = nrow(X), size = 1, prob = pi)
  
  return(list(X = X, y = y))
}

# Task 3
# i) 
n <- 10000

# ii) Create the X matrix
x <- runif(n, min = -1, max = 1)
X <- cbind(1, x)

# iii) choose true coefficients (intercept first, slope second).
beta_true <- c(0.5, 1.5)

# iv) simulate responses 
d <- sim_logistic(X = X, beta = beta_true)

# v) fit using our own IRLS function.
m <- fit_logistic(X = d$X, y = d$y)

# Estimate standard errors
cov_mat <- solve(m$info_mat)
se <- sqrt(diag(cov_mat))

results <- data.frame(
  Coefficient = c("Intercept (beta_0)", "Slope (beta_1)"),
  True = beta_true,
  Estimate = m$beta,
  Std.Error = se
)

knitr::kable(
  results,
  digits = 6,
  row.names = FALSE,
  col.names = c("Coefficient", "True value", "Estimate", "Standard error"),
  align = c("l", "r", "r", "r"),
  caption = "Parameter recovery for the simulated logistic regression model."
)

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#            ---- Part II: Simulating sampling distributions ---- 
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

# Task 4: fit the supplied data and plot the fitted logistic curve
logistic_data <- read.csv("logistic_data.csv")
model_data <- glm(y ~ x, data = logistic_data,
                  family = binomial(link = "logit"))
beta_hat <- coef(model_data)

# Predict on an ordered grid to draw a smooth fitted curve.
x_grid <- data.frame(
  x = seq(min(logistic_data$x), max(logistic_data$x), length.out = 500)
)
pi_grid <- predict(model_data, newdata = x_grid, type = "response")

plot(logistic_data$x, logistic_data$y,
     xlab = "x", ylab = "Response / fitted probability",
     ylim = c(-0.05, 1.05), pch = 19, col = "grey40",
     main = "Data and fitted logistic regression")
lines(x_grid$x, pi_grid, col = "blue", lwd = 2)
legend("topleft", inset = c(0.02, 0.12),
       legend = c("Observed response", "Fitted probability"),
       pch = c(19, NA), lty = c(NA, 1), col = c("grey40", "blue"),
       lwd = c(NA, 2), bty = "n", cex = 0.85)

# Task 5: simulate 10,000 draws from the sampling distributions
# Use the TRUE coefficients specified in Equation (1), not beta_hat.
beta_star <- c("(Intercept)" = 0, x = 1)

# Construct the design matrix once: the observed x values stay fixed.
X_data <- model.matrix(model_data)
B <- 10000L
beta_draws <- matrix(NA_real_, nrow = B, ncol = ncol(X_data),
                     dimnames = list(NULL, c("beta_0", "beta_1")))
deviance_draws <- numeric(B)

for (b in seq_len(B)) {
  # Only the Bernoulli responses are redrawn in each repetition.
  simulated_data <- sim_logistic(X = X_data, beta = beta_star)
  
  simulated_fit <- glm(
    y ~ x,
    data = data.frame(x = logistic_data$x, y = simulated_data$y),
    family = binomial(link = "logit")
  )
  
  # Store the maximum likelihood estimates and fitted residual deviance.
  beta_draws[b, ] <- coef(simulated_fit)
  deviance_draws[b] <- deviance(simulated_fit)
}

sampling_draws <- data.frame(beta_draws, deviance = deviance_draws)

#Task 6: Histogram and model comparison for Binomial

df_dev <- nrow(logistic_data) - length(beta_hat)   

x_max <- max(max(deviance_draws), qchisq(0.999, df = df_dev))
dev_grid <- seq(0, x_max, length.out = 500)
chisq_dens <- dchisq(dev_grid, df = df_dev)

hist_dev <- hist(deviance_draws, breaks = 50, plot = FALSE)

hist(deviance_draws, breaks = 50, freq = FALSE,
     col = "darkblue", border = "white",
     xlim = c(0,x_max),
     ylim = c(0, max(hist_dev$density, chisq_dens)),
     xlab = "Deviance", main = "Simulated deviances vs chi-square density")
lines(dev_grid, chisq_dens, col = "darkred", lwd = 2)
legend("topleft",
       legend = c("Simulated deviance", bquote(chi[.(df_dev)]^2 ~ "density")),
       fill = c("darkblue", NA), border = c("darkblue", NA),
       lty = c(NA, 1), col = c(NA, "darkred"), lwd = c(NA, 2), bty = "n")


p_values <- pchisq(deviance_draws, df = df_dev, lower.tail = FALSE)
type1_rate <- mean(p_values < 0.05)

knitr::kable(
  data.frame(
    Quantity = c("Nominal type I error rate", "Estimated true type I error rate"),
    Value = c("5.0%", sprintf("%.1f%%", 100 * type1_rate))
  ),
  align = c("l", "r"),
  caption = "Nominal versus simulated type I error rate."
)

eta_star <- as.vector(X_data %*% beta_star)
pi_star <- 1 / (1 + exp(-eta_star))
w_star <- pi_star * (1 - pi_star)
info_star <- t(X_data) %*% (w_star * X_data)
cov_star <- solve(info_star)

sd_star <- sqrt(diag(cov_star))   


grid_b0 <- seq(min(beta_draws[, 1]), max(beta_draws[, 1]), length.out = 500)
dens_b0 <- dnorm(grid_b0, mean = beta_star[1], sd = sd_star[1])
hist_b0 <- hist(beta_draws[, 1], breaks = 50, plot = FALSE)

hist(beta_draws[, 1], breaks = 50, freq = FALSE,
     col = "darkblue", border = "white",
     ylim = c(0, max(hist_b0$density, dens_b0)),
     xlab = expression(hat(beta)[0]),
     main = expression("Simulated " * hat(beta)[0] * " vs normal approximation"))
lines(grid_b0, dens_b0, col = "darkred", lwd = 2)
legend("topright", legend = c("Simulated draws", "Normal approximation"),
       fill = c("darkblue", NA), border = c("darkblue", NA),
       lty = c(NA, 1), col = c(NA, "darkred"), lwd = c(NA, 2), bty = "n")


grid_b1 <- seq(min(beta_draws[, 2]), max(beta_draws[, 2]), length.out = 500)
dens_b1 <- dnorm(grid_b1, mean = beta_star[2], sd = sd_star[2])
hist_b1 <- hist(beta_draws[, 2], breaks = 50, plot = FALSE)

hist(beta_draws[, 2], breaks = 50, freq = FALSE,
     col = "darkblue", border = "white",
     xlim = c(-2,4),
     ylim = c(0, max(hist_b1$density, dens_b1)),
     xlab = expression(hat(beta)[1]),
     main = expression("Simulated " * hat(beta)[1] * " vs normal approximation"))
lines(grid_b1, dens_b1, col = "darkred", lwd = 2)
legend("topright", legend = c("Simulated draws", "Normal approximation"),
       fill = c("darkblue", NA), border = c("darkblue", NA),
       lty = c(NA, 1), col = c(NA, "darkred"), lwd = c(NA, 2), bty = "n")





