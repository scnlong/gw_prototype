#include "hdf5_input.hpp"

#include <hdf5.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace gw {
namespace {

// The closer travels with the handle because files, datasets, dataspaces,
// attributes and datatypes have different HDF5 release functions.
class H5Object {
public:
    H5Object() = default;
    H5Object(hid_t id, herr_t (*closer)(hid_t)) : id_(id), closer_(closer) {}

    H5Object(const H5Object&) = delete;
    H5Object& operator=(const H5Object&) = delete;

    H5Object(H5Object&& other) noexcept : id_(other.id_), closer_(other.closer_) {
        other.id_ = -1;
        other.closer_ = nullptr;
    }

    H5Object& operator=(H5Object&& other) noexcept {
        if (this != &other) {
            close();
            id_ = other.id_;
            closer_ = other.closer_;
            other.id_ = -1;
            other.closer_ = nullptr;
        }
        return *this;
    }

    ~H5Object() { close(); }

    [[nodiscard]] hid_t get() const noexcept { return id_; }

private:
    hid_t id_{-1};
    herr_t (*closer_)(hid_t){nullptr};

    void close() noexcept {
        if (id_ >= 0 && closer_ != nullptr) {
            closer_(id_);
        }
        id_ = -1;
        closer_ = nullptr;
    }
};

[[nodiscard]] std::string dims_to_string(const std::vector<hsize_t>& dims) {
    std::ostringstream out;
    out << '(';
    for (std::size_t i = 0; i < dims.size(); ++i) {
        if (i != 0) {
            out << ", ";
        }
        out << dims[i];
    }
    out << ')';
    return out.str();
}

[[nodiscard]] std::size_t checked_dim(hsize_t value, const std::string& name) {
    if (value > static_cast<hsize_t>(std::numeric_limits<std::size_t>::max())) {
        throw std::runtime_error("HDF5 dataset dimension too large for size_t: " + name);
    }
    return static_cast<std::size_t>(value);
}

[[nodiscard]] std::vector<hsize_t> dataset_shape(hid_t dataset, const std::string& name) {
    H5Object space(H5Dget_space(dataset), H5Sclose);
    if (space.get() < 0) {
        throw std::runtime_error("Could not get dataspace for HDF5 dataset: " + name);
    }
    const int rank = H5Sget_simple_extent_ndims(space.get());
    if (rank < 0) {
        throw std::runtime_error("Could not get rank for HDF5 dataset: " + name);
    }
    std::vector<hsize_t> dims(static_cast<std::size_t>(rank));
    if (rank > 0 && H5Sget_simple_extent_dims(space.get(), dims.data(), nullptr) < 0) {
        throw std::runtime_error("Could not get shape for HDF5 dataset: " + name);
    }
    return dims;
}

[[nodiscard]] std::vector<double> read_f64_dataset(hid_t file, const std::string& name,
                                                  std::size_t rank, std::size_t nmo = 0) {
    H5Object dataset(H5Dopen2(file, name.c_str(), H5P_DEFAULT), H5Dclose);
    if (dataset.get() < 0) {
        throw std::runtime_error("Could not open HDF5 dataset: " + name);
    }
    const std::vector<hsize_t> dims = dataset_shape(dataset.get(), name);
    if (dims.size() != rank || (rank > 1 && !std::all_of(dims.begin(), dims.end(),
        [&](hsize_t dim) { return checked_dim(dim, name) == nmo; }))) {
        throw std::runtime_error("Invalid HDF5 shape for " + name + ": " + dims_to_string(dims));
    }

    // H5S_ALL reads the full dataset into this buffer. Check the shape and
    // element count before allocating, including for the rank-four ERI.
    const std::size_t count = rank == 1 ? checked_dim(dims.front(), name)
        : rank == 2 ? checked_product({nmo, nmo}) : checked_product({nmo, nmo, nmo, nmo});
    std::vector<double> values(count);
    if (count > 0 && H5Dread(dataset.get(), H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()) < 0) {
        throw std::runtime_error("Could not read HDF5 float64 dataset: " + name);
    }
    if (!std::all_of(values.begin(), values.end(), [](double value) { return std::isfinite(value); })) {
        throw std::runtime_error("Non-finite data in HDF5 dataset: " + name);
    }
    return values;
}

template <typename T>
[[nodiscard]] T read_scalar_attribute(hid_t file, const std::string& name, hid_t native_type) {
    H5Object attr(H5Aopen(file, name.c_str(), H5P_DEFAULT), H5Aclose);
    if (attr.get() < 0) {
        throw std::runtime_error("Could not open HDF5 file attribute: " + name);
    }
    // H5Aread reads every element in the attribute. The destination below
    // contains exactly one T, so require a scalar dataspace before reading.
    H5Object space(H5Aget_space(attr.get()), H5Sclose);
    if (space.get() < 0 || H5Sget_simple_extent_type(space.get()) != H5S_SCALAR) {
        throw std::runtime_error("Expected scalar HDF5 attribute: " + name);
    }
    H5Object type(H5Aget_type(attr.get()), H5Tclose);
    if (type.get() < 0 || H5Tget_class(type.get()) != H5Tget_class(native_type)) {
        throw std::runtime_error("Invalid numeric type for HDF5 attribute: " + name);
    }
    T value{};
    if (H5Aread(attr.get(), native_type, &value) < 0) {
        throw std::runtime_error("Could not read HDF5 file attribute: " + name);
    }
    return value;
}

} // namespace

GwInput read_gw_input_hdf5(const std::string& path) {
    H5Object file(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose);
    if (file.get() < 0) {
        throw std::runtime_error("Could not open HDF5 input file: " + path);
    }

    GwInput input;
    // Use the energy vector to establish nmo and validate scalar metadata
    // before allocating either of the larger integral arrays.
    input.mo_energy = read_f64_dataset(file.get(), "/mo_energy", 1);
    const std::size_t nmo = input.mo_energy.size();
    const long long nocc_i64 = read_scalar_attribute<long long>(file.get(), "nocc", H5T_NATIVE_LLONG);
    if (nocc_i64 <= 0 || static_cast<unsigned long long>(nocc_i64) >= nmo) {
        throw std::runtime_error("HDF5 input error: nocc must be in [1, nmo-1]");
    }
    input.nocc = static_cast<std::size_t>(nocc_i64);
    input.fermi_energy = read_scalar_attribute<double>(file.get(), "fermi_energy", H5T_NATIVE_DOUBLE);
    if (!std::isfinite(input.fermi_energy)) {
        throw std::runtime_error("HDF5 input error: fermi_energy must be finite");
    }
    input.vxc_mo = MatrixReal(nmo, nmo, read_f64_dataset(file.get(), "/vxc_mo", 2, nmo));
    input.eri_mo = Tensor4Real(nmo, nmo, nmo, nmo, read_f64_dataset(file.get(), "/eri_mo", 4, nmo));
    return input;
}

} // namespace gw
