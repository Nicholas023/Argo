#ifndef ARGO_PT_KD_MATH_HPP
#define ARGO_PT_KD_MATH_HPP

#include <cmath>
#include <stdexcept>

namespace argo {
namespace pt {

// Per-position logits distillation:
//   loss = (1 - lambda) * CE(student, label)
//        + lambda * T^2 * KL(softmax(teacher / T) || softmax(student / T))
// and, when grad is non-null, grad[i] = d loss / d student[i].
//
// The implementation works in double precision and forms log-probabilities directly
// from shifted, temperature-scaled logits (never log(softmax(...))).
// Negative round-off in the KL accumulation is intentionally preserved.
inline double kd_row(const double* student,
                     const float* teacher,
                     int vocab,
                     int label,
                     double temperature,
                     double lambda,
                     double* grad) {
    if (vocab < 1) {
        throw std::invalid_argument("kd_row: vocab must be at least 1");
    }
    if (student == nullptr || teacher == nullptr) {
        throw std::invalid_argument("kd_row: student and teacher must be non-null");
    }
    if (label < 0 || label >= vocab) {
        throw std::invalid_argument("kd_row: label is out of range");
    }
    if (!(temperature >= 0.01 && temperature <= 100.0)) {
        throw std::invalid_argument("kd_row: temperature must be in [0.01, 100]");
    }
    if (!(lambda >= 0.0 && lambda <= 1.0)) {
        throw std::invalid_argument("kd_row: lambda must be in [0, 1]");
    }

    double max_student = student[0];
    double max_teacher = static_cast<double>(teacher[0]);
    if (!std::isfinite(max_student) || !std::isfinite(max_teacher)) {
        throw std::invalid_argument("kd_row: logits must be finite");
    }
    for (int i = 1; i < vocab; ++i) {
        const double s = student[i];
        const double t = static_cast<double>(teacher[i]);
        if (!std::isfinite(s) || !std::isfinite(t)) {
            throw std::invalid_argument("kd_row: logits must be finite");
        }
        if (s > max_student) {
            max_student = s;
        }
        if (t > max_teacher) {
            max_teacher = t;
        }
    }

    const double inv_temperature = 1.0 / temperature;

    // Subtracting each row maximum before applying 1/T keeps every exp argument
    // at most zero and avoids overflow from large common offsets.
    auto shifted_student = [&](int i) -> double {
        return (student[i] - max_student) * inv_temperature;
    };
    auto shifted_teacher = [&](int i) -> double {
        return (static_cast<double>(teacher[i]) - max_teacher) * inv_temperature;
    };

    // The hard-label branch always uses unit temperature.
    double sum_hard = 0.0;
    double sum_student = 0.0;
    double sum_teacher = 0.0;
    for (int i = 0; i < vocab; ++i) {
        sum_hard += std::exp(student[i] - max_student);
        sum_student += std::exp(shifted_student(i));
        sum_teacher += std::exp(shifted_teacher(i));
    }
    const double log_z_student = std::log(sum_student);
    const double log_z_teacher = std::log(sum_teacher);

    const double ce = (max_student - student[label]) + std::log(sum_hard);
    double kl = 0.0;

    if (grad != nullptr) {
        const double teacher_weight = lambda * temperature;
        const double ce_weight = 1.0 - lambda;
        for (int i = 0; i < vocab; ++i) {
            const double log_p_student = shifted_student(i) - log_z_student;
            const double p_student = std::exp(log_p_student);
            const double log_p_teacher = shifted_teacher(i) - log_z_teacher;
            const double p_teacher = std::exp(log_p_teacher);
            if (p_teacher > 0.0) {
                kl += p_teacher * (log_p_teacher - log_p_student);
            }
            const double hard = std::exp(student[i] - max_student) / sum_hard;
            double g = ce_weight * hard + teacher_weight * (p_student - p_teacher);
            if (i == label) {
                g -= ce_weight;
            }
            grad[i] = g;
        }
    } else {
        for (int i = 0; i < vocab; ++i) {
            const double log_p_teacher = shifted_teacher(i) - log_z_teacher;
            const double p_teacher = std::exp(log_p_teacher);
            if (p_teacher > 0.0) {
                const double log_p_student = shifted_student(i) - log_z_student;
                kl += p_teacher * (log_p_teacher - log_p_student);
            }
        }
    }

    // Add the active terms separately so an inactive term at lambda == 0 or 1
    // cannot turn 0 * infinity into NaN.
    double loss = 0.0;
    if (lambda < 1.0) {
        loss += (1.0 - lambda) * ce;
    }
    if (lambda > 0.0) {
        loss += lambda * temperature * temperature * kl;
    }
    return loss;
}

}  // namespace pt
}  // namespace argo

#endif  // ARGO_PT_KD_MATH_HPP
